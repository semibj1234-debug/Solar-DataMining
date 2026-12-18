#%% 0. Config
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm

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

# 시각화 헬퍼 함수 및 컬러맵 정의
cmap_na = ListedColormap(['#E0E0E0', '#E53935'])
norm_na = BoundaryNorm([-0.5, 0.5, 1.5], cmap_na.N)

def plot_map(series, title, cmap, norm, labels=None, ytick_step=30):
    matrix = (
        series.to_frame('value')
        .assign(날짜=lambda x: x.index.normalize(), 시=lambda x: x.index.hour)
        .pivot(index='날짜', columns='시', values='value')
        .reindex(columns=range(24))
    )
    fig, ax = plt.subplots(figsize=(12, 6))
    im = ax.imshow(matrix.to_numpy(dtype=float), aspect='auto', interpolation='nearest', cmap=cmap, norm=norm)
    ax.set_xticks(range(0, 24, 2), [f'{h:02d}:00' for h in range(0, 24, 2)])
    ax.set_yticks(range(0, len(matrix), ytick_step), matrix.index[::ytick_step].strftime('%Y-%m-%d'))
    ax.set(title=title, xlabel='시간', ylabel='날짜')
    cbar = fig.colorbar(im, ax=ax, ticks=range(len(labels)) if labels else None)
    if labels:
        cbar.ax.set_yticklabels(labels)
    plt.tight_layout()
    plt.show()
    return matrix


#%% 1.1 데이터 로드 및 형변환
weather_files = [
    'weather_220401_230331.csv', 'weather_20230401_20240331.csv',
    'weather_20240401_20250331.csv', 'weather_20250401_20260331.csv',
    'weather_20260401_20260630.csv', 'weather_20230331.csv',
    'weather_20240331.csv', 'weather_20250331.csv',
    'weather_20260331.csv', 'weather_20260630.csv',
    'weather_20260301_20260331.csv'
]
weather = pd.concat(
    [pd.read_csv(DATA_DIR / f, encoding='cp949', low_memory=False) for f in weather_files],
    ignore_index=True
)
target = pd.read_csv(DATA_DIR / 'target_한국동서발전(주)_태양광 발전량 데이터.csv', encoding='cp949')
meta = pd.read_csv(DATA_DIR / 'META_기상관측.csv', encoding='cp949')

weather['일시'] = pd.to_datetime(weather['일시'])
target['날짜'] = pd.to_datetime(target['날짜'])
meta[['시작일', '종료일']] = meta[['시작일', '종료일']].apply(pd.to_datetime, errors='coerce')


#%% 1.2(meta) 데이터 정합성
# 1. 원본 스키마 및 지점-지점명 불일치(이설/명칭변경) 현황 파악
print("원본 meta 고유 수 (지점, 지점명):", meta['지점'].nunique(), meta['지점명'].nunique())
check = meta.groupby('지점')[['지점명', '위도', '경도']].nunique()
check_diff = check[(check['지점명'] > 1) & ((check['위도'] > 1) | (check['경도'] > 1))]
print("좌표/명칭 변경 지점 목록:")
print(meta[meta['지점'].isin(check_diff.index)][['지점', '지점명', '위도', '경도']].sort_values('지점'))

# 2. 폐쇄된 구 지점 제거 및 지점당 최신 이력 1개만 유지 (전단사화)
meta['종료일_정렬'] = meta['종료일'].fillna(pd.Timestamp('2099-12-31'))
obs_start_date = pd.Timestamp('2015-01-01')
meta_clean = meta[meta['종료일_정렬'] >= obs_start_date].copy()

meta_clean = (
    meta_clean.sort_values(by=['지점', '종료일_정렬', '시작일'], ascending=[True, False, False])
    .drop_duplicates(subset=['지점'], keep='first')
    .drop(columns=['종료일_정렬'])
    .reset_index(drop=True)
)

print("정제 후 meta 고유 수 (지점, 지점명):", meta_clean['지점'].nunique(), meta_clean['지점명'].nunique())
assert len(meta_clean) == meta_clean['지점'].nunique() == meta_clean['지점명'].nunique(), "meta 전단사 검증 실패"
meta = meta_clean[['지점', '위도', '경도']].copy()


#%% 1.2(target) 데이터 정합성
# 1. 위경도 열 교환 및 용량 단위 변환 (MW -> kW)
target[['위도', '경도']] = target[['경도', '위도']].to_numpy()
target['설비용량(kW)'] = target.pop('설비용량(MW)') * 1000
hour_cols = [f"{i:02d}시" for i in range(1, 25)]
static_cols = ['경도', '위도', '설비용량(kW)']
day_keys = ['발전기명', '날짜']

# 2. 전체 날짜 그리드 확장 및 중복 충돌(서로 다른 값이 기록된 동일 일자) 마스킹 처리
full_dates = pd.date_range(start=target['날짜'].min(), end=target['날짜'].max(), freq='D')
generators = target['발전기명'].unique()
grid = pd.MultiIndex.from_product([generators, full_dates], names=day_keys).to_frame(index=False)

# 정적 메타 정보(좌표, 용량) 매핑
plant_static = (
    target.sort_values('날짜')
    .drop_duplicates(subset=['발전기명'], keep='last')[['발전기명'] + static_cols]
)
target_clean = grid.merge(plant_static, on='발전기명', how='left')

# 일별 발전량 수치형 변환 및 중복 충돌 확인
daily_obs = target[day_keys + hour_cols].copy()
daily_obs[hour_cols] = daily_obs[hour_cols].apply(pd.to_numeric, errors='coerce')

duplicate_days = daily_obs.loc[daily_obs.duplicated(day_keys, keep=False)]
target_conflicts = duplicate_days.groupby(day_keys)[hour_cols].nunique().gt(1)
daily_values = daily_obs.groupby(day_keys)[hour_cols].first()
daily_values.loc[target_conflicts.index] = daily_values.loc[target_conflicts.index].mask(target_conflicts)
print('중복 발전 기록에서 충돌로 제외한 시간 수:', int(target_conflicts.sum().sum()))

target_clean = target_clean.merge(daily_values, on=day_keys, how='left', validate='one_to_one')

# 3. 물리적 범위(0 ~ 설비용량*1000 Wh) 검증 및 결측 패턴 시각화
assert not ((target_clean[hour_cols].gt(target_clean['설비용량(kW)'] * 1000, axis=0)) | (target_clean[hour_cols] < 0)).any().any(), "물리적 범위 초과 이상치 존재"

for name in generators:
    s = target_clean.loc[target_clean['발전기명'] == name].set_index('날짜')[hour_cols].stack(dropna=False)
    hours = s.index.get_level_values(1).str.replace('시', '').astype(int) - 1
    s.index = s.index.get_level_values(0) + pd.to_timedelta(hours, unit='h')
    plot_map(s.isna().astype(int), title=f'{name} - 결측 유무 히트맵', cmap=cmap_na, norm=norm_na, labels=['정상', '결측'])

# 4. 미수집 종료 구간 제외 및 Wide -> Long 변환 (단위: Wh -> kWh)
target_clean = target_clean.loc[~((target_clean['발전기명'] == '울산태양광#1') & (target_clean['날짜'] >= '2026-06-10'))].reset_index(drop=True)

target_long = target_clean.melt(
    id_vars=day_keys + static_cols, value_vars=hour_cols,
    var_name='시간', value_name='발전량_Wh'
)
end_hour = target_long.pop('시간').str.rstrip('시').astype(int)
target_long['일시'] = target_long.pop('날짜') + pd.to_timedelta(end_hour, unit='h')
target_long['발전량'] = target_long.pop('발전량_Wh') / 1000.0  # kWh 단위로 통일

# 실측 결측 행 제거 및 정합성 검증
print('실측 발전량이 없는 시간 수(제거 대상):', target_long['발전량'].isna().sum())
target_long = target_long.dropna(subset=['발전량']).sort_values(['발전기명', '일시']).reset_index(drop=True)

assert target_long['설비용량(kW)'].gt(0).all(), '설비용량은 양수여야 함'
assert not target_long.duplicated(['발전기명', '일시']).any(), '발전량 중복 확인'
print('발전량 자료 좌표 및 용량 요약:')
print(target_long[['발전기명', '위도', '경도', '설비용량(kW)']].drop_duplicates())


#%% 1.2(weather) 데이터 정합성
# 1. 중복 제거 및 정렬
print('기상 중복 행 수:', weather.duplicated(['지점', '일시']).sum())
weather = (
    weather.drop_duplicates(['지점', '일시'])
    .sort_values(['지점', '일시'])
    .reset_index(drop=True)
)

# 2. QC 플래그 매핑 및 수치형 변환
cols = weather.columns
qc_cols = {cols[i - 1]: c for i, c in enumerate(cols) if 'QC플래그' in c and i > 0}
for c, qc in qc_cols.items():
    weather[c] = pd.to_numeric(weather[c], errors='coerce')
    weather[qc] = pd.to_numeric(weather[qc], errors='coerce')

# 풍향은 순환형 변수이므로 일반 선형보간 대상에서 제외
weather_cols = [c for c in qc_cols if '풍향' not in c]
print('변수별 관측 지점 수:')
print(weather.groupby('지점')[weather_cols].count().gt(0).sum())

# 3. 검증용 원본 관측값 보존 (QC=0 또는 QC 미기록)
observed = weather[['지점', '일시'] + weather_cols].copy()
for c in weather_cols:
    observed[c] = observed[c].where(weather[qc_cols[c]].eq(0) | weather[qc_cols[c]].isna())
observed.loc[weather['강수량(mm)'].isna() & weather['강수량 QC플래그'].isna(), '강수량(mm)'] = 0

# 4. 연도 분할 경계를 넘지 않도록 내부 시간 보간 수행
weather['period'] = np.select(
    [weather['일시'].dt.year <= 2024, weather['일시'].dt.year == 2025],
    ['train', 'val'], default='test'
)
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
            lambda s: s.interpolate(method='time', limit_area='inside')
        ).to_numpy()
        weather.loc[keep_nan, c] = np.nan

weather = weather.reset_index()[['지점', '일시'] + weather_cols]

# 5. 기상 자료와 발전량 자료 간 시간 교집합 필터링
weather_times = pd.Index(weather['일시'].unique())
print('기상 기록과 시각이 겹치지 않는 발전량 행 수:', (~target_long['일시'].isin(weather_times)).sum())
target_long = target_long[target_long['일시'].isin(weather_times)].reset_index(drop=True)


#%% 2.1 공간 분할 및 전처리
station_meta = (
    meta[meta['지점'].isin(weather['지점'])].dropna(subset=['위도', '경도'])
    .set_index('지점').sort_index()
)
plant_meta = target_long[['위도', '경도']].drop_duplicates().reset_index(drop=True)
plant_meta.index.name = 'plant_id'
target_long = target_long.merge(plant_meta.reset_index(), on=['위도', '경도'], how='left')

# 단위구 좌표 변환 (Chord distance와 대권거리의 순서 일치)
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
print('공간 분할 (학습관측소, 검증관측소, 발전소):', len(train_stns), len(val_stns), len(plant_meta))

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
print('시간 분할 (Train, Val, Test 행 수):', train_idx.sum(), val_idx.sum(), test_idx.sum())

# 발전기 범주는 Train 기준으로 고정하여 One-Hot Encoding
categories = target_long.loc[train_idx, '발전기명'].unique()
generator = pd.Categorical(target_long['발전기명'], categories=categories)
generator_dummies = pd.get_dummies(generator, prefix='발전기', drop_first=True, dtype=float)


#%% 2.3 실험1 : OLS, 1NN, DCT, SLP (기존 모델 구성 유지)
models = {
    'OLS': LinearRegression(),
    '1NN': KNeighborsRegressor(n_neighbors=1),
    'DCT': DecisionTreeRegressor(random_state=SEED),
    'SLP': TransformedTargetRegressor(
        regressor=MLPRegressor(hidden_layer_sizes=(), activation='identity',
                               solver='lbfgs', alpha=0, max_iter=500, random_state=SEED),
        transformer=StandardScaler()
    )
}

def spatial(model, X_train, Y_train, X_pred):
    pred = np.full((len(Y_train), len(X_pred)), np.nan)
    for i, y in enumerate(Y_train):
        valid = np.isfinite(y)
        if valid.sum() < MIN_STATIONS:
            continue
        fitted = clone(model).fit(X_train[valid], y[valid])
        pred[i] = fitted.predict(X_pred)
    return pred

# Step 1: 공간 검증(2022~2024년) 및 전체 기간 발전소 위치 기상 보간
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
    Y_sp_val = (
        observed.pivot(index='일시', columns='지점', values=c)
        .reindex(index=piv_tr.index, columns=val_stns).to_numpy()
    )
    
    mask = np.isfinite(Y_sp_val) & (np.isfinite(Y_sp_train).sum(axis=1) >= MIN_STATIONS)[:, None]
    if not mask.any():
        print('공간 검증 불가 변수 제외:', c)
        continue
    
    used_cols.append(c)
    prediction_index = pd.MultiIndex.from_product([piv.index, plant_meta.index], names=['일시', 'plant_id'])
    
    for name, model in models.items():
        val_pred = spatial(model, X_sp_train, Y_sp_train, X_sp_val)
        spatial_scores.append({
            '변수': c, '모델': name,
            'MAE': mean_absolute_error(Y_sp_val[mask], val_pred[mask]),
            'RMSE': np.sqrt(mean_squared_error(Y_sp_val[mask], val_pred[mask])),
            'N': mask.sum()
        })
        plant_pred = spatial(model, X_sp_all, Y_sp_all, X_sp_plant)
        plant_data[name][c] = pd.Series(plant_pred.ravel(), index=prediction_index).reindex(plant_keys).to_numpy()
    print('공간 보간 완료:', c)

spatial_result = pd.DataFrame(spatial_scores)
print("\n[Step 1 공간 보간 MAE 결과]")
print(spatial_result.pivot(index='변수', columns='모델', values='MAE'))

# Step 2: 보간된 기상 데이터를 활용한 발전량 예측 모델 학습 및 평가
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
    # 결측 대체 및 표준화는 각 실험의 Train 데이터에서만 적합
    medians = X.loc[train_idx, scale_cols].median()
    X[scale_cols] = X[scale_cols].fillna(medians)
    scaler = StandardScaler().fit(X.loc[train_idx, scale_cols])
    X[scale_cols] = scaler.transform(X[scale_cols])
    X_tm[name] = X
    
    fitted = clone(model).fit(X.loc[train_idx], y_tm_train)
    pred = np.clip(fitted.predict(X.loc[val_idx]), 0, None)
    power_models[name] = fitted
    val_predictions[name] = pred
    
    power_scores.append({
        '실험': f'{name}+{name}',
        'MAE': mean_absolute_error(y_tm_val, pred),
        'RMSE': np.sqrt(mean_squared_error(y_tm_val, pred)),
        'NMAE(%)': np.mean(np.abs(y_tm_val - pred) / capacity_val) * 100
    })

power_result = pd.DataFrame(power_scores).sort_values('NMAE(%)')
print("\n[Step 2 발전량 예측 검증 결과]")
print(power_result.to_string(index=False))

fig, axes = plt.subplots(1, 3, figsize=(13, 4))
for ax, metric in zip(axes, ['MAE', 'RMSE', 'NMAE(%)']):
    ax.bar(power_result['실험'], power_result[metric])
    ax.set_title(metric)
    ax.tick_params(axis='x', rotation=30)
plt.tight_layout()
plt.show()


#%% 2.4 잔차분석 (2025 Validation 기준)
residual = target_long.loc[val_idx, ['일시', '발전기명', '발전량']].copy()
residual['hour'] = residual['일시'].dt.hour
residual['month'] = residual['일시'].dt.month
for name in models:
    residual[name] = residual['발전량'] - val_predictions[name]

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

# %% 6. 발전기별 시간당 발전량 결측 히트맵
# 전체 코드 실행 후 추가 실행 가능
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch

def plot_power_missing_map(name):
    # target_clean은 날짜 × 24시간 형태이므로 stack/pivot 없이 바로 사용
    daily = (
        target_clean.loc[target_clean["발전기명"].eq(name), ["날짜", *hour_cols]]
        .set_index("날짜")
        .sort_index()
    )
    if daily.empty:
        raise ValueError(f"발전기 자료가 없습니다: {name}")

    missing = daily[hour_cols].isna()
    n_missing = int(missing.to_numpy().sum())
    n_total = missing.size

    colors = ["#E0E0E0", "#E53935"]
    cmap = ListedColormap(colors)
    norm = BoundaryNorm([-0.5, 0.5, 1.5], cmap.N)

    fig, ax = plt.subplots(figsize=(11.5, 6.2))
    fig.subplots_adjust(left=0.12, right=0.98, top=0.85, bottom=0.13)

    ax.imshow(
        missing.to_numpy(dtype=np.uint8),
        aspect="auto",
        interpolation="nearest",
        cmap=cmap,
        norm=norm,
    )

    # 4년치 날짜를 한 장에 표시하면 하루짜리 결측이 축소 과정에서
    # 사라질 수 있어, 실제 결측 셀에만 가는 빨간 선을 한 번 더 표시
    day_pos, hour_pos = np.where(missing.to_numpy())
    ax.hlines(
        day_pos, hour_pos - 0.5, hour_pos + 0.5,
        colors=colors[1], linewidths=0.5,
    )

    # 원자료의 01시~24시는 각 1시간 구간의 종료 시각
    tick_cols = [0, 3, 7, 11, 15, 19, 23]
    ax.set_xticks(tick_cols, [hour_cols[i] for i in tick_cols])
    ax.set_xlabel("발전량 집계 종료 시각 (24시 = 다음 날 00시)")
    ax.set_ylabel("원자료 날짜")

    # 첫날·마지막 날과 매년 1월 1일만 표시해 발표 화면에서도 읽히게 함
    year_starts = np.flatnonzero(
        (daily.index.month == 1) & (daily.index.day == 1)
    )
    tick_days = np.unique(np.r_[0, year_starts, len(daily) - 1])
    ax.set_yticks(tick_days, daily.index[tick_days].strftime("%Y-%m-%d"))

    fig.suptitle(
        f"{name} | 시간당 발전량 결측 현황",
        x=0.12, y=0.97, ha="left", fontsize=17, fontweight="bold",
    )
    ax.set_title(
        f"전체 {n_total:,}개 시간 구간 중 결측 {n_missing:,}개 "
        f"({n_missing / n_total:.2%})",
        loc="left", fontsize=11, pad=10,
    )
    ax.legend(
        handles=[
            Patch(facecolor=colors[0], label="실측값 있음"),
            Patch(facecolor=colors[1], label="결측"),
        ],
        loc="lower right", bbox_to_anchor=(1, 1.01),
        ncol=2, frameon=False, borderaxespad=0,
    )

    # 기존 코드의 그림 저장 함수 사용
    save_figure(fig, f"06_발전량_결측히트맵_{name}.png")
    return missing


# 발전기 5기 각각 저장. 반환값은 원자료 날짜 × 종료 시각의 결측 여부 표.
power_missing_maps = {
    name: plot_power_missing_map(name)
    for name in target_clean["발전기명"].drop_duplicates()
}