#%% 0. config
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.compose import TransformedTargetRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error

DATA_DIR = Path('C:/Users/user/내 드라이브/01_KIT/01_3학년 2학기/데이터마이닝/Term Project')
SEED = 42
N_TRAIN = 70
MIN_STATIONS = 4
plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False

#%% 1.1 데이터 로드 및 형변환
weather_files = ['weather_220401_230331.csv', 'weather_20230401_20240331.csv',
                 'weather_20240401_20250331.csv', 'weather_20250401_20260331.csv',
                 'weather_20260401_20260630.csv', 'weather_20230331.csv',
                 'weather_20240331.csv', 'weather_20250331.csv',
                 'weather_20260331.csv', 'weather_20260630.csv',
                 'weather_20260301_20260331.csv']
weather = pd.concat([pd.read_csv(DATA_DIR / f, encoding='cp949', low_memory=False)
                     for f in weather_files], ignore_index=True)
target = pd.read_csv(DATA_DIR / 'target_한국동서발전(주)_태양광 발전량 데이터.csv', encoding='cp949')
meta = pd.read_csv(DATA_DIR / 'META_기상관측.csv', encoding='cp949')
weather['일시'] = pd.to_datetime(weather['일시'])
target['날짜'] = pd.to_datetime(target['날짜'])

#%% 1.2 데이터 EDA 및 전처리
# 정합성 및 중복
print('기상 중복:', weather.duplicated(['지점', '일시']).sum())
print('메타 중복:', meta.duplicated('지점').sum())
print('좌표 변경 지점:')
print(meta.groupby('지점')[['위도', '경도']].nunique().query('위도 > 1 or 경도 > 1'))
weather = (weather.drop_duplicates(['지점', '일시'])
           .sort_values(['지점', '일시']).reset_index(drop=True))
meta = meta.drop_duplicates('지점')[['지점', '위도', '경도']].copy()
# 기존 EDA 결과: 발전량 자료의 위경도 열 교환 및 용량 단위 변환
target[['위도', '경도']] = target[['경도', '위도']].to_numpy()
target['설비용량(kW)'] = target.pop('설비용량(MW)') * 1000

# QC: 원본의 관측변수 바로 뒤에 QC 열이 배치된 구조 사용
cols = weather.columns
qc_cols = {cols[i-1]: c for i, c in enumerate(cols) if 'QC플래그' in c and i > 0}
print(qc_cols)
for c, qc in qc_cols.items():
    weather[c] = pd.to_numeric(weather[c], errors='coerce')
    weather[qc] = pd.to_numeric(weather[qc], errors='coerce')
    print(c, pd.crosstab(weather[c].isna(), weather[qc].fillna(-1)))
# 풍향은 순환형이므로 이번 실험의 일반 선형보간 대상에서 제외
weather_cols = [c for c in qc_cols if '풍향' not in c]
print('변수별 관측 지점 수:')
print(weather.groupby('지점')[weather_cols].count().gt(0).sum())

# 검증용 원본 관측값 보존: QC=0 또는 QC 미기록
observed = weather[['지점', '일시'] + weather_cols].copy()
for c in weather_cols:
    observed[c] = observed[c].where(weather[qc_cols[c]].eq(0) | weather[qc_cols[c]].isna())

# 강수량은 QC 미기록 결측을 무강수로 해석한다는 기존 가정 적용
observed.loc[weather['강수량(mm)'].isna() & weather['강수량 QC플래그'].isna(), '강수량(mm)'] = 0

# 결측 보간이 연도 분할 경계를 넘지 않도록 처리
weather['period'] = np.select([weather['일시'].dt.year <= 2024,
                               weather['일시'].dt.year == 2025], ['train', 'val'], default='test')
weather = weather.set_index('일시')
for c in weather_cols:
    qc = weather[qc_cols[c]]
    if c == '강수량(mm)':
        weather.loc[qc.isin([1, 9]), c] = np.nan
        weather.loc[weather[c].isna() & qc.isna(), c] = 0
    else:
        keep_nan = weather[c].isna() & ~qc.isin([0, 1])
        weather.loc[qc.isin([1, 9]), c] = np.nan
        weather[c] = weather.groupby(['지점', 'period'], sort=False)[c].transform(
            lambda s: s.interpolate(method='time', limit_area='inside')).to_numpy()
        weather.loc[keep_nan, c] = np.nan
weather = weather.reset_index()[['지점', '일시'] + weather_cols]

# 발전량 wide -> long (01~24시는 종료 시각으로 가정)
id_cols = ['날짜', '경도', '위도', '발전기명', '설비용량(kW)']
hour_cols = [f'{h:02d}시' for h in range(1, 25)]
target_long = target.melt(id_vars=id_cols, value_vars=hour_cols,
                          var_name='시간', value_name='발전량')
target_long['일시'] = target_long['날짜'] + pd.to_timedelta(
    target_long['시간'].str.replace('시', '').astype(int), unit='h')
target_long['발전량'] = pd.to_numeric(target_long['발전량'], errors='coerce')
target_long = (target_long.drop(columns=['날짜', '시간']).dropna(subset=['발전량'])
               .sort_values(['발전기명', '일시']).reset_index(drop=True))
print('발전량 자료 좌표 및 용량:')
print(target_long[['발전기명', '위도', '경도', '설비용량(kW)']].drop_duplicates())
assert target_long['설비용량(kW)'].gt(0).all(), '설비용량은 양수여야 함'
assert not target_long.duplicated(['발전기명', '일시']).any(), '발전량 중복 확인'
# 기상 자료가 존재하는 시각만 비교
weather_times = pd.Index(weather['일시'].unique())
print('기상 시각 미매칭 발전량 행:', (~target_long['일시'].isin(weather_times)).sum())
target_long = target_long[target_long['일시'].isin(weather_times)].reset_index(drop=True)

#%% 2.1 공간 분할 및 전처리
station_meta = (meta[meta['지점'].isin(weather['지점'])].dropna(subset=['위도', '경도'])
                .set_index('지점').sort_index())
plant_meta = target_long[['위도', '경도']].drop_duplicates().reset_index(drop=True)
plant_meta.index.name = 'plant_id'
target_long = target_long.merge(plant_meta.reset_index(), on=['위도', '경도'], how='left')

# 단위구 좌표 (chord distance와 대권거리의 순서가 같음)
coord_cols = ['sx', 'sy', 'sz']
for loc in [station_meta, plant_meta]:
    lat, lon = np.radians(loc['위도']), np.radians(loc['경도'])
    loc['sx'] = np.cos(lat) * np.cos(lon)
    loc['sy'] = np.cos(lat) * np.sin(lon)
    loc['sz'] = np.sin(lat)
    assert np.isfinite(loc[coord_cols].to_numpy()).all(), '공간 좌표 확인'

stn_ids = np.random.default_rng(SEED).permutation(station_meta.index.to_numpy())
train_stns, val_stns = np.sort(stn_ids[:N_TRAIN]), np.sort(stn_ids[N_TRAIN:])
all_stns = station_meta.index.to_numpy()
assert len(val_stns) > 0 and len(plant_meta) > 0, '공간 분할 확인'
print('공간 분할:', len(train_stns), len(val_stns), len(plant_meta))
X_sp_train = station_meta.loc[train_stns, coord_cols].to_numpy()
X_sp_val = station_meta.loc[val_stns, coord_cols].to_numpy()
X_sp_all = station_meta.loc[all_stns, coord_cols].to_numpy()
X_sp_plant = plant_meta[coord_cols].to_numpy()
center = X_sp_train.mean(axis=0)
scale = np.sqrt(X_sp_train.var(axis=0).mean())
assert scale > 0, '공간 좌표 분산 확인'
X_sp_train = (X_sp_train - center) / scale
X_sp_val = (X_sp_val - center) / scale
X_sp_all = (X_sp_all - center) / scale
X_sp_plant = (X_sp_plant - center) / scale

#%% 2.2 시간 분할 및 전처리
hour = target_long['일시'].dt.hour
doy = target_long['일시'].dt.dayofyear - 1
year_length = np.where(target_long['일시'].dt.is_leap_year, 366, 365)
target_long['hour_sin'] = np.sin(2 * np.pi * hour / 24)
target_long['hour_cos'] = np.cos(2 * np.pi * hour / 24)
target_long['doy_sin'] = np.sin(2 * np.pi * doy / year_length)
target_long['doy_cos'] = np.cos(2 * np.pi * doy / year_length)
time_cols = ['hour_sin', 'hour_cos', 'doy_sin', 'doy_cos']
year = target_long['일시'].dt.year
train_idx = year.between(2022, 2024)
val_idx = year.eq(2025)
test_idx = year.eq(2026)
assert train_idx.any() and val_idx.any() and test_idx.any(), '시간 분할 확인'
print('시간 분할:', train_idx.sum(), val_idx.sum(), test_idx.sum())
# 발전기 범주는 Train 기준으로 고정
categories = target_long.loc[train_idx, '발전기명'].unique()
generator = pd.Categorical(target_long['발전기명'], categories=categories)
generator_dummies = pd.get_dummies(generator, prefix='발전기', drop_first=True, dtype=float)
# 실제 기상변수 스케일링은 Step 1 예측 생성 후, 실험별로 Train에서 적합

#%% 2.4 실험1: OLS+OLS, 1NN+1NN, DCT+DCT, SLP+SLP
models = {
    'OLS': LinearRegression(),
    '1NN': KNeighborsRegressor(n_neighbors=1),
    'DCT': DecisionTreeRegressor(random_state=SEED),
    'SLP': TransformedTargetRegressor(
        regressor=MLPRegressor(hidden_layer_sizes=(), activation='identity',
                               solver='lbfgs', alpha=0, max_iter=500, random_state=SEED),
        transformer=StandardScaler())
}

# 시점별 단일 기상변수 보간: 모델 간 공통 좌표와 표본 기준 사용
def spatial(model, X_train, Y_train, X_pred):
    pred = np.full((len(Y_train), len(X_pred)), np.nan)
    for i, y in enumerate(Y_train):
        valid = np.isfinite(y)
        if valid.sum() < MIN_STATIONS:
            continue
        fitted = clone(model).fit(X_train[valid], y[valid])
        pred[i] = fitted.predict(X_pred)
    return pred

# Step 1: 공간 검증은 2022~2024년, 발전소 보간은 전체 기간
plant_data = {name: target_long.copy() for name in models}
plant_keys = pd.MultiIndex.from_frame(target_long[['일시', 'plant_id']])
spatial_scores = []
used_cols = []
for c in weather_cols:
    piv = weather.pivot(index='일시', columns='지점', values=c)
    piv = piv.reindex(index=piv.index.intersection(pd.DatetimeIndex(target_long['일시'].unique())))
    piv_tr = piv[piv.index.year <= 2024]
    Y_sp_train = piv_tr.reindex(columns=train_stns).to_numpy()
    Y_sp_all = piv.reindex(columns=all_stns).to_numpy()
    Y_sp_val = (observed.pivot(index='일시', columns='지점', values=c)
                .reindex(index=piv_tr.index, columns=val_stns).to_numpy())
    mask = np.isfinite(Y_sp_val) & (np.isfinite(Y_sp_train).sum(axis=1) >= MIN_STATIONS)[:, None]
    if not mask.any():
        print('공간 검증 불가 변수 제외:', c)
        continue
    used_cols.append(c)
    prediction_index = pd.MultiIndex.from_product([piv.index, plant_meta.index], names=['일시', 'plant_id'])
    for name, model in models.items():
        val_pred = spatial(model, X_sp_train, Y_sp_train, X_sp_val)
        spatial_scores.append({'변수': c, '모델': name,
                               'MAE': mean_absolute_error(Y_sp_val[mask], val_pred[mask]),
                               'RMSE': np.sqrt(mean_squared_error(Y_sp_val[mask], val_pred[mask])),
                               'N': mask.sum()})
        # 검증 후 97개 관측소를 사용해 발전소 기상 추정
        plant_pred = spatial(model, X_sp_all, Y_sp_all, X_sp_plant)
        plant_data[name][c] = pd.Series(plant_pred.ravel(), index=prediction_index).reindex(plant_keys).to_numpy()
    print('공간 보간 완료:', c)

spatial_result = pd.DataFrame(spatial_scores)
print(spatial_result.pivot(index='변수', columns='모델', values='MAE'))
# Step 2: 각 실험의 보간 기상으로 동일 계열 발전량 모델 학습
# 모든 실험에서 학습값이 존재하는 공통 변수만 유지
used_cols = [c for c in used_cols if all(plant_data[n].loc[train_idx, c].notna().any() for n in models)]
assert used_cols, '사용 가능한 기상변수 없음'
scale_cols = used_cols + ['설비용량(kW)']
feature_cols = scale_cols + time_cols
power_scores = []
power_models = {}
X_tm = {}
val_predictions = pd.DataFrame(index=target_long.index[val_idx])
y_tm_train = target_long.loc[train_idx, '발전량'].to_numpy()
y_tm_val = target_long.loc[val_idx, '발전량'].to_numpy()
capacity_val = target_long.loc[val_idx, '설비용량(kW)'].to_numpy()

for name, model in models.items():
    X = pd.concat([plant_data[name][feature_cols], generator_dummies], axis=1)
    # 결측 대체 및 표준화는 각 실험의 Train에서만 적합
    medians = X.loc[train_idx, scale_cols].median()
    X[scale_cols] = X[scale_cols].fillna(medians)
    scaler = StandardScaler().fit(X.loc[train_idx, scale_cols])
    X[scale_cols] = scaler.transform(X[scale_cols])
    X_tm[name] = X
    fitted = clone(model).fit(X.loc[train_idx], y_tm_train)
    pred = np.clip(fitted.predict(X.loc[val_idx]), 0, None)
    power_models[name] = fitted
    val_predictions[name] = pred
    power_scores.append({'실험': f'{name}+{name}',
                         'MAE': mean_absolute_error(y_tm_val, pred),
                         'RMSE': np.sqrt(mean_squared_error(y_tm_val, pred)),
                         'NMAE(%)': np.mean(np.abs(y_tm_val - pred) / capacity_val) * 100})

power_result = pd.DataFrame(power_scores).sort_values('NMAE(%)')
print(power_result.to_string(index=False))
fig, axes = plt.subplots(1, 3, figsize=(13, 4))
for ax, metric in zip(axes, ['MAE', 'RMSE', 'NMAE(%)']):
    ax.bar(power_result['실험'], power_result[metric])
    ax.set_title(metric)
    ax.tick_params(axis='x', rotation=30)
plt.tight_layout()
plt.show()

#%% 2.5 잔차 분석 (2025 Validation만 사용)
residual = target_long.loc[val_idx, ['일시', '발전기명', '발전량']].copy()
residual['hour'] = residual['일시'].dt.hour
residual['month'] = residual['일시'].dt.month
for name in models:
    residual[name] = residual['발전량'] - val_predictions[name]
residual_long = residual.melt(id_vars=['일시', '발전기명', '발전량', 'hour', 'month'],
                              value_vars=list(models), var_name='모델', value_name='잔차')
fig, axes = plt.subplots(2, 2, figsize=(14, 8))
axes[0, 0].boxplot([residual[name].to_numpy() for name in models], showfliers=False)
axes[0, 0].set_xticks(range(1, len(models) + 1), list(models))
axes[0, 0].set_title('잔차 분포')
for ax, group in [(axes[0, 1], 'hour'), (axes[1, 0], 'month')]:
    means = residual.groupby(group)[list(models)].mean()
    for name in models:
        ax.plot(means.index, means[name], label=name)
    ax.set_title(group + '별 평균 잔차')
    ax.legend()
residual.groupby('발전기명')[list(models)].mean().plot.bar(ax=axes[1, 1])
axes[1, 1].set_title('발전기별 평균 잔차')
axes[1, 1].tick_params(axis='x', rotation=30)
for ax in axes.flat:
    ax.axhline(0, color='black', linestyle='--', linewidth=1)
plt.tight_layout()
plt.show()
