"""태양광 발표 그림 9장. DATA_DIR을 확인한 뒤 위에서부터 실행한다. 추가 패키지: lightgbm."""
#%% 0. Config
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import font_manager

from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.compose import TransformedTargetRegressor
from sklearn.preprocessing import StandardScaler

DATA_DIR = Path('C:/Users/user/내 드라이브/01_KIT/01_3학년 2학기/데이터마이닝/Term Project')
SEED = 42
N_TRAIN = 70
MIN_STATIONS = 4

fonts = {font.name for font in font_manager.fontManager.ttflist}
for font in ['Malgun Gothic', 'AppleGothic', 'Noto Sans CJK KR', 'NanumGothic', 'Noto Sans CJK JP']:
    if font in fonts:
        plt.rcParams['font.family'] = font
        break
plt.rcParams['axes.unicode_minus'] = False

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

# 3. 시간당 발전량(Wh)의 물리적 범위 검증
assert not ((target_clean[hour_cols].gt(target_clean['설비용량(kW)'] * 1000, axis=0)) | (target_clean[hour_cols] < 0)).any().any(), "물리적 범위 초과 이상치 존재"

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


# %% 그림 저장 설정 (기존 코드 2.2까지 실행한 세션은 여기부터)
from lightgbm import LGBMRegressor
from threadpoolctl import threadpool_limits

fig_dir = Path.home() / 'solar_figures' / 'ppt'
fig_dir.mkdir(parents=True, exist_ok=True)
blue, teal, orange = '#345985', '#127B78', '#B64F27'
plt.rcParams.update({'font.size': 12, 'axes.spines.top': False, 'axes.spines.right': False})


def save_figure(fig, filename):
    path = fig_dir / filename
    fig.savefig(path, dpi=160, facecolor='white')
    plt.close(fig)
    print(path)


# %% 03. 발전소와 가장 가까운 관측소의 위치 및 거리
# 단위구에서 가까운 순서로 관측소를 찾고, 발표용 km 표기만 대권거리로 변환한다.
stations_xyz = station_meta[coord_cols].to_numpy()
plants_xyz = plant_meta[coord_cols].to_numpy()
chords = np.linalg.norm(plants_xyz[:, None] - stations_xyz[None, :], axis=2)
nearest = chords.argmin(axis=1)
dist_km = 2 * 6371.0 * np.arcsin(np.clip(chords.min(axis=1) / 2, 0, 1))
station_names = meta_clean.set_index('지점')['지점명'].reindex(station_meta.index)
location_ids = [f'P{i + 1}' for i in range(len(plant_meta))]
fig, (ax, bars) = plt.subplots(1, 2, figsize=(12, 5.5), layout='constrained')
ax.scatter(station_meta['경도'], station_meta['위도'], s=15, color=blue, alpha=.55, label='ASOS')
ax.scatter(plant_meta['경도'], plant_meta['위도'], s=65, color=orange, label='발전소 위치')
for i, (_, point) in enumerate(plant_meta.iterrows()):
    station = station_meta.iloc[nearest[i]]
    ax.plot([point['경도'], station['경도']], [point['위도'], station['위도']], color=orange, lw=1)
    ax.annotate(location_ids[i], (point['경도'], point['위도']), xytext=(6, 4), textcoords='offset points')
ax.set(title='관측소와 발전소의 위치', xlabel='경도 (°)', ylabel='위도 (°)')
ax.set_aspect(1 / np.cos(np.deg2rad(station_meta['위도'].mean())))
ax.legend()
labels = [f'{pid} → {name}' for pid, name in zip(location_ids, station_names.iloc[nearest])]
bars.barh(range(len(labels)), dist_km, color=teal)
bars.set_yticks(range(len(labels)), labels)
bars.bar_label(bars.containers[0], fmt='%.1f', padding=4)
bars.margins(x=.18)
bars.set(title='가장 가까운 ASOS까지의 거리', xlabel='대권거리 (km)')
save_figure(fig, '03_발전소와_관측소.png')

# %% 05. 실제 행 단위와 결합 키
fig, ax = plt.subplots(figsize=(12, 4.8), layout='constrained')
ax.axis('off')
rows = [
    ['관측소 메타', '정제 후 지점 1개', f'{len(meta_clean):,}행', '지점 ↔ 지점명 확인, 위·경도 부여'],
    ['기상 관측', '지점 × 일시', f'{len(weather):,}행', '지점으로 좌표 연결, 시각별 기상 추정'],
    ['발전량', '발전기 × 종료 일시', f'{len(target_long):,}행', '위·경도로 위치 식별, 같은 시각에 결합'],
]
table = ax.table(cellText=rows, colLabels=['자료', '한 행의 단위', '정제 후 규모', '연결 방법'],
                 colWidths=[.15, .22, .16, .47], cellLoc='left', bbox=[.01, .22, .98, .64])
table.auto_set_font_size(False)
table.set_fontsize(13)
for (r, c), cell in table.get_celld().items():
    cell.set_edgecolor('white')
    cell.set_facecolor(blue if r == 0 else ['#EDF3F7', '#F6F8FA'][r % 2])
    cell.get_text().set_color('white' if r == 0 else '#182C41')
ax.set_title('관측소 위치에서 발전기별 시간당 발전량까지')
ax.text(.02, .08, f"발전기 {target_long['발전기명'].nunique()}기  ·  서로 다른 위치 {len(plant_meta)}곳"
        "  ·  원자료의 24시 발전량은 다음 날 00시 종료 구간에 연결", transform=ax.transAxes)
save_figure(fig, '05_자료구조와_결합키.png')

# %% 06. 변수별 결측률 (동일한 지점·시간 행을 분모로 사용)
missing_pct = pd.DataFrame({
    'QC 적용 관측값': [100 * observed[c].isna().mean() for c in weather_cols],
    '처리 후': [100 * weather[c].isna().mean() for c in weather_cols],
}, index=weather_cols)
fig, ax = plt.subplots(figsize=(11, max(4.8, .5 * len(weather_cols))), layout='constrained')
missing_pct.plot.barh(ax=ax, color=[blue, teal], width=.76)
ax.set(title='기상 변수별 결측률', xlabel='전체 지점·시간 행 중 결측 비율 (%)', ylabel='')
ax.legend(loc='best')
fig.supxlabel('두 계열 모두 무강수 대치 규칙을 포함하며, 처리 후 값에는 허용된 시간 보간이 포함됨', fontsize=11)
save_figure(fig, '06_기상변수별_결측.png')

# %% 07. 학습 기간에서 일중·계절 패턴 확인
eda = target_long.loc[train_idx, ['발전기명', '일시', '발전량', '설비용량(kW)']].copy()
eda['이용률'] = 100 * eda['발전량'] / eda['설비용량(kW)']  # 한 시간 구간 (%)
fig, axes = plt.subplots(1, 2, figsize=(12, 5.4), layout='constrained', sharey=True)
for ax, key, label, ticks in [(axes[0], eda['일시'].dt.hour, '종료 시각 (시)', range(0, 24, 3)),
                              (axes[1], eda['일시'].dt.month, '월', range(1, 13))]:
    profile = eda.groupby([key, '발전기명'])['이용률'].mean().unstack()
    profile.plot(ax=ax, marker='o', markersize=3, legend=False)
    ax.set(xlabel=label, xticks=list(ticks), ylabel='평균 이용률 (%)')
axes[1].legend(fontsize=9)
fig.suptitle('2022–2024 학습 기간의 발전기별 일중·계절 패턴')
save_figure(fig, '07_일중_계절패턴.png')

# %% 08. 공간·시간 검증 대상
fig, (ax, bars) = plt.subplots(1, 2, figsize=(12, 5), layout='constrained')
for ids, name, color in [(train_stns, '학습', blue), (val_stns, '공간 검증', orange)]:
    loc = station_meta.loc[ids]
    ax.scatter(loc['경도'], loc['위도'], s=24, color=color, label=f'{name} {len(ids)}곳')
ax.set(title='1단계 | 관측소 단위 분할', xlabel='경도 (°)', ylabel='위도 (°)')
ax.legend()
counts = [int(mask.sum()) for mask in [train_idx, val_idx, test_idx]]
bars.bar(['2022–24\n학습', '2025\n검증', '2026\n시험용 보류'], counts, color=[blue, orange, '#A6B0B8'])
bars.bar_label(bars.containers[0], labels=[f'{n:,}' for n in counts], padding=3)
bars.margins(y=.15)
bars.set(title='2단계 | 발전량 행을 연도순으로 분할', ylabel='발전기 × 시간 (행)')
save_figure(fig, '08_시공간분할.png')

# %% 09. 실제 관측소 좌표 및 주기 인코딩
fig = plt.figure(figsize=(12, 5), layout='constrained')
ax = fig.add_subplot(121, projection='3d')
ax.scatter(*X_sp_train.T, s=12, color=blue, alpha=.7)
ax.scatter(*X_sp_plant.T, s=42, color=orange, marker='^')
ax.set(title='단위구 3차원 좌표', xlabel='sx', ylabel='sy', zlabel='sz')
wave = fig.add_subplot(122)
hours = np.arange(25)
wave.plot(hours, np.sin(2 * np.pi * hours / 24), color=blue, label='sin')
wave.plot(hours, np.cos(2 * np.pi * hours / 24), color=teal, label='cos')
wave.set(title='24시간 주기 인코딩', xlabel='시각 (24 = 다음 날 0시)', xticks=np.arange(0, 25, 4))
wave.legend()
fig.supxlabel('좌표는 학습 관측소 평균과 공통 척도로 변환  ·  연중 주기는 365/366일 기준'
              '\n발전량 모델의 기상·용량 입력은 학습 기간의 평균과 표준편차로 표준화', fontsize=11)
save_figure(fig, '09_좌표_스케일링_주기.png')

# %% 10. 공간보간 4종 × 발전량 모델 4종
from time import perf_counter
from sklearn.base import clone

# 연월별 네 시간대(00–05, 06–11, 12–17, 18–23)에서 각각 뽑을 시각 수. None이면 전체 시각.
TIMES_PER_BAND = 3
spatial_models = {
    '1NN': KNeighborsRegressor(n_neighbors=1),
    'OLS': LinearRegression(),
    'LGBM': LGBMRegressor(n_estimators=30, num_leaves=7, min_child_samples=5,
                          random_state=SEED, n_jobs=1, verbosity=-1),
    'MLP': TransformedTargetRegressor(
        regressor=MLPRegressor(hidden_layer_sizes=(8,), solver='lbfgs', max_iter=80, random_state=SEED),
        transformer=StandardScaler(),
    ),
}
power_models = {
    '1NN': KNeighborsRegressor(n_neighbors=1),
    'OLS': LinearRegression(),
    'LGBM': LGBMRegressor(n_estimators=120, num_leaves=31, n_jobs=2, verbosity=-1, random_state=SEED),
    'MLP': TransformedTargetRegressor(
        regressor=MLPRegressor(hidden_layer_sizes=(32,), early_stopping=True, max_iter=120, random_state=SEED),
        transformer=StandardScaler(),
    ),
}
names = list(spatial_models)
fig, ax = plt.subplots(figsize=(11, 5), layout='constrained')
ax.axis('off')
design = [[f'{a} → {b}' for b in names] for a in names]
tab = ax.table(cellText=design, rowLabels=names, colLabels=names, cellLoc='center', bbox=[.12, .17, .85, .70])
tab.auto_set_font_size(False)
tab.set_fontsize(14)
ax.set_title('행 = 기상 공간보간 모델    |    열 = 시간당 발전량 모델')
ax.text(.5, .05, '각 행의 기상 입력을 한 번 계산하고 네 발전량 모델이 공유', ha='center')
save_figure(fig, '10_기준모델_비교설계.png')

# %% 11-A. 네 방법이 동일한 시각·지점에서 비교되도록 한 번만 표본 추출
eligible = target_long.loc[train_idx | val_idx, '일시'].drop_duplicates().sort_values().reset_index(drop=True)
times = eligible
if TIMES_PER_BAND is not None:
    if TIMES_PER_BAND < 1:
        raise ValueError('TIMES_PER_BAND는 양의 정수 또는 None으로 지정하세요.')
    shuffled = eligible.sample(frac=1, random_state=SEED)
    times = shuffled.groupby([shuffled.dt.to_period('M'), shuffled.dt.hour // 6]).head(TIMES_PER_BAND)
times = pd.DatetimeIndex(times.sort_values())
plant_sample = target_long.loc[target_long['일시'].isin(times)].copy()
time_pos = times.get_indexer(plant_sample['일시'])
site_pos = plant_meta.index.get_indexer(plant_sample['plant_id'])
space_period = times.year <= 2024
weather_sample = weather.loc[weather['일시'].isin(times) & weather['지점'].isin(train_stns)]
truth_sample = observed.loc[observed['일시'].isin(times[space_period]) & observed['지점'].isin(val_stns)]
site_weather = {name: pd.DataFrame(index=plant_sample.index) for name in names}
destinations = np.vstack([X_sp_val, X_sp_plant])
space_mae = {}
space_n = {}
print(f'전체 {len(eligible):,}시각 중 {len(times):,}시각, {len(plant_sample):,}개 발전기·시간 행')
print(f'공간 모델 적합 상한 {len(times) * len(weather_cols) * len(names):,}회 (결측 시각 제외 전)')

# 한 시각에 한 번 적합하고, 검증 관측소와 발전소를 동시에 추정한다.
# 검증 관측소는 발전소 기상을 추정할 때도 입력에서 제외한다.
for col in weather_cols:
    start = perf_counter()
    donors = weather_sample.pivot(index='일시', columns='지점', values=col).reindex(index=times, columns=train_stns)
    truth = truth_sample.pivot(index='일시', columns='지점', values=col).reindex(index=times, columns=val_stns)
    actual = truth.to_numpy(dtype=float)
    available = np.isfinite(donors.to_numpy(dtype=float)).sum(axis=1) >= MIN_STATIONS
    score_mask = available[:, None] & np.isfinite(actual)
    if not score_mask.any():
        continue
    space_n[col] = int(score_mask.sum())
    space_mae[col] = {}
    output = np.full((len(times), len(destinations)), np.nan)
    with threadpool_limits(limits=1):
        for name, estimator in spatial_models.items():
            for i in np.flatnonzero(available):
                values = donors.iloc[i].to_numpy(dtype=float)
                valid = np.isfinite(values)
                estimator.fit(X_sp_train[valid], values[valid])
                output[i] = estimator.predict(destinations)
            space_mae[col][name] = np.abs(output[:, :len(val_stns)][score_mask] - actual[score_mask]).mean()
            site_weather[name][col] = output[time_pos, len(val_stns) + site_pos]
    print(f'{col}: {perf_counter() - start:.1f}초, 공간 검증 {space_n[col]:,}건', flush=True)

if not space_mae:
    raise ValueError('공간 검증 표본이 없습니다. 추출 시각 수 또는 관측소 분할을 확인하세요.')
space_table = pd.DataFrame.from_dict(space_mae, orient='index')[names]
print('공간 검증 MAE (각 변수 원 단위)')
print(space_table.assign(N=pd.Series(space_n)))

# %% 11-B. 같은 표본에서 네 보간 입력 각각에 네 발전량 모델 적용
train_sample = plant_sample['일시'].dt.year.le(2024)
val_sample = plant_sample['일시'].dt.year.eq(2025)
val_y = plant_sample.loc[val_sample, '발전량'].to_numpy()
val_capacity = plant_sample.loc[val_sample, '설비용량(kW)'].to_numpy()
common_cols = [c for c in space_table.index if all(df.loc[train_sample, c].notna().any() for df in site_weather.values())]
if not common_cols:
    raise ValueError('네 보간 모델이 공통으로 제공한 학습 기상 변수가 없습니다.')
scores = []
residuals = {}
for space_name, frame in site_weather.items():
    inputs = frame[common_cols].assign(설비용량=plant_sample['설비용량(kW)'])
    inputs = inputs.fillna(inputs.loc[train_sample].median())
    scaled = StandardScaler().fit(inputs.loc[train_sample]).transform(inputs)
    features = np.column_stack([scaled, plant_sample[time_cols], generator_dummies.loc[plant_sample.index]])
    with threadpool_limits(limits=2):
        for power_name, estimator in power_models.items():
            model = clone(estimator).fit(features[train_sample], plant_sample.loc[train_sample, '발전량'])
            prediction = np.maximum(model.predict(features[val_sample]), 0)
            err = val_y - prediction
            scores.append((space_name, power_name, np.abs(err).mean(), np.sqrt(np.mean(err**2)),
                           100 * np.mean(np.abs(err) / val_capacity)))
            residuals[space_name, power_name] = err
results = pd.DataFrame(scores, columns=['공간', '발전량', 'MAE', 'RMSE', 'NMAE'])
matrix = results.pivot(index='공간', columns='발전량', values='NMAE').loc[names, names]
best = results.loc[results['NMAE'].idxmin()]
best_pair = (best['공간'], best['발전량'])
print(results.round(3).to_string(index=False))

# %% 11. 기상 복원 오차와 발전량 오차, 검증 최저 NMAE 조합의 잔차
fig, axes = plt.subplots(1, 3, figsize=(17, max(5.3, .40 * len(space_table) + 2)),
                         layout='constrained', gridspec_kw={'width_ratios': [1.7, 1, 1.1]})
axes[0].axis('off')
axes[0].set_title('관측소 복원 MAE (변수 원 단위)')
rows = [[col] + [f'{v:.3g}' for v in row] for col, row in space_table.iterrows()]
tab = axes[0].table(cellText=rows, colLabels=['변수'] + names, colWidths=[.32] + [.17]*4, loc='center', cellLoc='center')
tab.auto_set_font_size(False)
tab.set_fontsize(10)
tab.scale(1, 1.6)
ax = axes[1]
ax.imshow(matrix, cmap='Blues', alpha=.55, aspect='auto')
ax.set(xticks=range(4), xticklabels=names, yticks=range(4), yticklabels=names,
       xlabel='발전량 모델', ylabel='공간 모델', title='발전량 NMAE (%)')
for i, j in np.ndindex(matrix.shape):
    ax.text(j, i, f'{matrix.iloc[i, j]:.2f}', ha='center', va='center')
hours = plant_sample.loc[val_sample, '일시'].dt.hour
hour_error = pd.Series(residuals[best_pair], index=hours.index).groupby(hours).mean().reindex(range(24))
axes[2].plot(hour_error.index, hour_error.values, marker='o', ms=4, color=teal)
axes[2].axhline(0, color='gray', lw=1)
axes[2].set(title=f'{best_pair[0]} → {best_pair[1]} 평균 잔차', xlabel='종료 시각 (시)', ylabel='실측 − 추정 (kWh)')
fig.supxlabel(f'공간 검증: 2022–2024년 제외 관측소   |   발전량 검증: 2025년 {len(val_y):,}개 발전기·시간 행', fontsize=11)
save_figure(fig, '11_검증오차와_잔차.png')

#%%
# 실험 1. 동일 모델 파이프라인 비교
experiment1 = (
    results.loc[results['공간'] == results['발전량']]
    .set_index('공간')
    .loc[names]
    .reset_index()
)

# 실험 2. 발전량 모델 OLS 고정
experiment2 = (
    results.loc[results['발전량'] == 'OLS']
    .set_index('공간')
    .loc[names]
    .reset_index()
)

experiment2['RMSE 감소량'] = (
    experiment2.loc[experiment2['공간'] == '1NN', 'RMSE'].iloc[0]
    - experiment2['RMSE']
)

experiment2['NMAE 감소량(%p)'] = (
    experiment2.loc[experiment2['공간'] == '1NN', 'NMAE'].iloc[0]
    - experiment2['NMAE']
)

matrix_rmse = (
    results.pivot(index='공간', columns='발전량', values='RMSE')
    .loc[names, names]
)

print('\n=== 실험 1. 전체 파이프라인 비교 ===')
print(experiment1.round(3).to_string(index=False))

print('\n=== 실험 2. 공간보간 효과 비교 ===')
print(experiment2.round(3).to_string(index=False))

#%% 11. 공간보간 및 발전량 모델 비교, 잔차 분석
fig, axes = plt.subplots(
    2, 2,
    figsize=(14, max(9, .48 * len(space_table) + 5)),
    layout='constrained'
)

# 1. 공간보간 MAE
ax = axes[0, 0]
ax.axis('off')
ax.set_title('관측소 복원 MAE (변수 원 단위)')

rows = [
    [col] + [f'{v:.3g}' for v in row]
    for col, row in space_table.iterrows()
]

tab = ax.table(
    cellText=rows,
    colLabels=['변수'] + names,
    colWidths=[.32] + [.17] * 4,
    loc='center',
    cellLoc='center'
)
tab.auto_set_font_size(False)
tab.set_fontsize(11)
tab.scale(1, 1.6)

# 2. RMSE 및 NMAE 비교
for ax, mat, title in [
    (axes[0, 1], matrix_rmse, '발전량 RMSE (kWh)'),
    (axes[1, 0], matrix, '발전량 NMAE (%)')
]:
    ax.imshow(mat, cmap='Blues', alpha=.55, aspect='auto')
    ax.set(
        xticks=range(4), xticklabels=names,
        yticks=range(4), yticklabels=names,
        xlabel='발전량 모델',
        ylabel='공간보간 모델',
        title=title
    )

    for i, j in np.ndindex(mat.shape):
        ax.text(
            j, i, f'{mat.iloc[i, j]:.2f}',
            ha='center', va='center'
        )

# 3. 최저 NMAE 조합의 시각별 평균 잔차
hours = plant_sample.loc[val_sample, '일시'].dt.hour

hour_error = (
    pd.Series(residuals[best_pair], index=hours.index)
    .groupby(hours)
    .mean()
    .reindex(range(24))
)

axes[1, 1].plot(
    hour_error.index, hour_error.values,
    marker='o', ms=4, color=teal
)
axes[1, 1].axhline(0, color='gray', lw=1)
axes[1, 1].set(
    title=f'{best_pair[0]} → {best_pair[1]} 평균 잔차',
    xlabel='종료 시각 (시)',
    ylabel='실측 − 추정 (kWh)',
    xticks=range(0, 24, 3)
)

fig.supxlabel(
    f'공간 검증: 2022–2024년 제외 관측소'
    f'  |  발전량 검증: 2025년 {len(val_y):,}행',
    fontsize=11
)

save_figure(fig, '11_검증오차와_잔차.png')

#%% 12-A. LGBM Importance 기반 변수 선택
from itertools import combinations

target_space = 'MLP'

# 기존 실험과 동일한 전처리
inputs = site_weather[target_space][common_cols].assign(
    설비용량=plant_sample['설비용량(kW)']
)
inputs = inputs.fillna(inputs.loc[train_sample].median())

scaler = StandardScaler().fit(inputs.loc[train_sample])

scaled_df = pd.DataFrame(
    scaler.transform(inputs),
    columns=inputs.columns,
    index=inputs.index
)

controls = pd.concat([
    scaled_df[['설비용량']],
    plant_sample[time_cols],
    generator_dummies.loc[plant_sample.index]
], axis=1)

X_baseline = pd.concat([
    scaled_df[common_cols],
    controls
], axis=1)

# Random Feature 추가
X_random = X_baseline.copy()
rng = np.random.default_rng(SEED)
X_random['Random'] = rng.standard_normal(len(X_random))

# LGBM 학습
lgbm = clone(power_models['LGBM']).fit(
    X_random.loc[train_sample].to_numpy(),
    plant_sample.loc[train_sample, '발전량']
)

# Gain Importance
importance = pd.Series(
    lgbm.booster_.feature_importance(importance_type='gain'),
    index=X_random.columns
).sort_values(ascending=False)

importance = importance / importance.sum() * 100

# Random Feature보다 중요한 기상변수 선택
selected_cols = importance[
    (importance > importance['Random'])
    & importance.index.isin(common_cols)
].index.tolist()

print('=== LGBM Feature Importance (%) ===')
print(importance.round(4))

print('\n=== 선택된 기상변수 ===')
print(selected_cols)


#%% 12-B. Feature Importance 시각화
plot_imp = importance.sort_values()

colors = [
    orange if c == 'Random'
    else teal if c in selected_cols
    else blue
    for c in plot_imp.index
]

fig, ax = plt.subplots(figsize=(10, 7), layout='constrained')

bars = ax.barh(
    plot_imp.index,
    plot_imp.values,
    color=colors
)

ax.axvline(
    importance['Random'],
    color=orange,
    linestyle='--',
    label='Random Feature'
)

ax.bar_label(bars, fmt='%.2f', padding=3)
ax.margins(x=.15)

ax.set(
    title='LGBM Feature Importance',
    xlabel='Relative Gain (%)'
)
ax.legend()

save_figure(fig, '12_변수중요도.png')


#%% 12-C. Importance 기반 Feature Engineering
from itertools import combinations

X_interaction = X_baseline.copy()

for a, b in combinations(selected_cols, 2):
    X_interaction[f'{a} × {b}'] = (
        scaled_df[a] * scaled_df[b]
    )

print('기존 입력 차원:', X_baseline.shape[1])
print('개선 입력 차원:', X_interaction.shape[1])
print('추가된 교호작용 항:', X_interaction.shape[1] - X_baseline.shape[1])


#%% 12-D. MLP + LGBM 개선 실험
experiments = {
    'Baseline': X_baseline,
    'Interaction': X_interaction
}

scores_fe = []
residuals_fe = {}

for name, X in experiments.items():

    model = clone(power_models['LGBM']).fit(
        X.loc[train_sample].to_numpy(),
        plant_sample.loc[train_sample, '발전량']
    )

    prediction = np.maximum(
        model.predict(X.loc[val_sample].to_numpy()), 0
    )

    err = val_y - prediction

    scores_fe.append({
        'Model': name,
        'Features': X.shape[1],
        'MAE': np.abs(err).mean(),
        'RMSE': np.sqrt(np.mean(err**2)),
        'NMAE': 100 * np.mean(np.abs(err) / val_capacity)
    })

    residuals_fe[name] = err

results_fe = pd.DataFrame(scores_fe).set_index('Model')

metrics = ['MAE', 'RMSE', 'NMAE']

improvement = (
    (results_fe.loc['Baseline', metrics]
     - results_fe.loc['Interaction', metrics])
    / results_fe.loc['Baseline', metrics] * 100
)

print('\n=== 개선 모델 성능 비교 ===')
print(results_fe.round(4))

print('\n=== 상대적 오차 감소율 (%) ===')
print(improvement.round(4))
#%% 12-E. 개선 전후 성능 및 잔차 비교
fig, axes = plt.subplots(1, 4, figsize=(17, 5),
                         layout='constrained')

for ax, metric in zip(axes[:3], metrics):

    bars = ax.bar(
        results_fe.index,
        results_fe[metric],
        color=[blue, teal]
    )

    ax.bar_label(bars, fmt='%.3f', padding=4)
    ax.margins(y=.2)
    ax.set_title(f'{metric} ({improvement[metric]:+.2f}% 개선)')
    ax.set_ylabel('%' if metric == 'NMAE' else 'kWh')

# 시간대별 평균 잔차
hours = plant_sample.loc[val_sample, '일시'].dt.hour

for (name, err), color in zip(
    residuals_fe.items(), [blue, teal]
):
    profile = (
        pd.Series(err, index=hours.index)
        .groupby(hours)
        .mean()
        .reindex(range(24))
    )

    axes[3].plot(
        profile.index, profile.values,
        marker='o', markersize=3,
        color=color, label=name
    )

axes[3].axhline(0, color='gray', linestyle='--')
axes[3].set(
    title='시간대별 평균 잔차',
    xlabel='Hour',
    ylabel='Residual (kWh)'
)
axes[3].legend()

fig.suptitle('MLP + LGBM : Interaction Feature Engineering')

save_figure(fig, '12_최종모델_개선비교.png')
#%% 12. MLP + LGBM 변수별 잔차 분석

X_res = site_weather['MLP'].loc[val_sample, common_cols]
res = residuals['MLP', 'LGBM']

fig, axes = plt.subplots(3, 3, figsize=(15, 11),
                         layout='constrained')

for ax, col in zip(axes.flat, common_cols):

    df_res = pd.DataFrame({
        'X': X_res[col].to_numpy(),
        'Residual': res
    }).dropna()

    # 잔차 산점도
    ax.scatter(df_res['X'], df_res['Residual'],
               alpha=.25, s=12, color=blue)

    # 분위수 구간별 평균 잔차
    df_res['Bin'] = pd.qcut(df_res['X'], q=10,
                           duplicates='drop')

    profile = df_res.groupby('Bin', observed=True)[
        ['X', 'Residual']
    ].mean()

    ax.plot(profile['X'], profile['Residual'],
            color=orange, marker='o', linewidth=2)

    ax.axhline(0, color='gray', linestyle='--')
    ax.set(xlabel=col, ylabel='Residual (kWh)')

fig.suptitle('MLP + LGBM : Feature-wise Residual Analysis',
             fontsize=18)

save_figure(fig, '12_변수별_잔차분석.png')
#%% 12. MLP + LGBM 발전기별 잔차 분석

df_res = plant_sample.loc[val_sample, [
    '발전기명', '일시', '발전량', '설비용량(kW)'
]].copy()

df_res['잔차'] = residuals['MLP', 'LGBM']
df_res['절대잔차'] = df_res['잔차'].abs()
df_res['제곱잔차'] = df_res['잔차'] ** 2
df_res['정규화절대잔차'] = (
    df_res['절대잔차'] / df_res['설비용량(kW)'] * 100
)

summary = df_res.groupby('발전기명').agg(
    N=('잔차', 'size'),
    Bias=('잔차', 'mean'),
    MAE=('절대잔차', 'mean'),
    RMSE=('제곱잔차', lambda x: np.sqrt(x.mean())),
    NMAE=('정규화절대잔차', 'mean'),
    SSE=('제곱잔차', 'sum')
)

summary['전체 제곱오차 기여율(%)'] = (
    summary['SSE'] / summary['SSE'].sum() * 100
)

print(summary.round(3))

fig, ax = plt.subplots(figsize=(12, 5),
                       layout='constrained')

df_res.boxplot(column='잔차', by='발전기명', ax=ax)

ax.axhline(0, color='gray', linestyle='--')
ax.set(title='MLP + LGBM 발전기별 잔차',
       xlabel='', ylabel='Residual (kWh)')

plt.suptitle('')
plt.xticks(rotation=15)
plt.show()
#%% 발전기별 정규화 잔차 분석

df_res['NResidual'] = (
    df_res['잔차'] / df_res['설비용량(kW)'] * 100
)

fig, ax = plt.subplots(figsize=(12, 5),
                       layout='constrained')

df_res.boxplot(
    column='NResidual',
    by='발전기명',
    ax=ax
)

ax.axhline(0, color='gray', linestyle='--')
ax.set(title='MLP + LGBM 발전기별 정규화 잔차',
       xlabel='', ylabel='Normalized Residual (%)')

plt.suptitle('')
plt.xticks(rotation=15)
plt.show()

print(summary.round(3).to_string())
#%% 13. 공간보간의 독립적인 기여 비교
fig, axes = plt.subplots(
    1, 2,
    figsize=(12, 5),
    layout='constrained'
)

for ax, col, label in [
    (axes[0], 'RMSE 감소량', 'RMSE 감소량 (kWh)'),
    (axes[1], 'NMAE 감소량(%p)', 'NMAE 감소량 (%p)')
]:
    gain = experiment2.set_index('공간')[col]

    bars = ax.barh(
        gain.index,
        gain,
        color=[teal if g > 0 else blue for g in gain]
    )

    ax.axvline(0, color='gray', lw=1)
    ax.bar_label(bars, fmt='%+.3f', padding=4)
    ax.margins(x=.25)

    ax.set(
        title=f'1NN 대비 {label}',
        xlabel=label,
        ylabel='공간보간 모델'
    )

fig.suptitle('발전량 모델을 OLS로 고정한 공간보간 비교')

fig.supxlabel(
    '기준 모델: 변수·시각별 최근접 유효 관측소(1NN)'
    '  |  양수는 예측오차 감소'
    '  |  2025년 검증',
    fontsize=11
)

save_figure(fig, '13_공간보간_기여도.png')
# %% 5. 발표용 그림 — 관측소 메타데이터 정합성 불일치 예제
def plot_station_history_example():
    import textwrap
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt

    # 기존 분석의 meta, meta_clean은 수정하지 않는다.
    raw = pd.read_csv(DATA_DIR / "META_기상관측.csv", encoding="cp949")
    cols = ["지점", "지점명", "위도", "경도", "시작일", "종료일"]
    raw = raw[cols].copy()

    for col in ["시작일", "종료일"]:
        raw[col] = pd.to_datetime(raw[col], errors="coerce")

    # 기존 1.2(meta)와 동일한 필터와 우선순위로 대표 행을 선택한다.
    raw["종료일_정렬"] = raw["종료일"].fillna(pd.Timestamp("2099-12-31"))
    eligible = raw.loc[raw["종료일_정렬"] >= pd.Timestamp("2015-01-01")]
    kept = (
        eligible.sort_values(
            ["지점", "종료일_정렬", "시작일"],
            ascending=[True, False, False],
        )
        .drop_duplicates("지점", keep="first")
        .set_index("지점", drop=False)
    )

    # ① 명칭과 좌표가 모두 다른 사례 ② 명칭만 다른 사례
    # ③ 같은 이름으로 좌표가 달라진 사례 순으로 찾는다.
    # 앞선 두 경우가 없으면 그림 제목도 실제 사례에 맞춰 바뀐다.
    cases = []
    for station_id, group in raw.groupby("지점", sort=True):
        if station_id not in kept.index:
            continue

        selected = kept.loc[station_id]
        for idx, row in group.iterrows():
            name_changed = (
                pd.notna(row["지점명"]) and pd.notna(selected["지점명"])
                and row["지점명"] != selected["지점명"]
            )
            coord_changed = any(
                pd.notna(row[c]) and pd.notna(selected[c])
                and not np.isclose(row[c], selected[c], rtol=0, atol=1e-8)
                for c in ["위도", "경도"]
            )
            if not (name_changed or coord_changed):
                continue

            priority = 0 if name_changed and coord_changed else 1 if name_changed else 2
            cases.append((priority, station_id, idx, name_changed, coord_changed))

    if not cases:
        print("대표 행과 비교해 지점명 또는 좌표가 다른 실제 행을 찾지 못했습니다.")
        return

    _, station_id, other_idx, name_changed, coord_changed = min(
        cases, key=lambda item: item[:3]
    )
    selected = kept.loc[station_id]
    other = raw.loc[other_idx]

    print(f"\n[지점번호 {station_id}] 원자료의 전체 이력")
    print(
        raw.loc[raw["지점"].eq(station_id), cols]
        .sort_values(["시작일", "종료일"])
        .to_string(index=False)
    )
    print("\n[기존 정제 규칙으로 선택된 대표 행]")
    print(selected[cols].to_frame().T.to_string(index=False))

    def format_date(value):
        return "미기록" if pd.isna(value) else value.strftime("%Y-%m-%d")

    def format_coord(row):
        return ", ".join(
            "미기록" if pd.isna(row[c]) else f"{row[c]:.5f}".rstrip("0").rstrip(".")
            for c in ["위도", "경도"]
        )

    changed = "지점명과 좌표" if name_changed and coord_changed else (
        "지점명" if name_changed else "좌표"
    )

    navy, blue, teal = "#132038", "#335984", "#087F79"
    grey, pale = "#475569", "#EAF4F2"

    fig, ax = plt.subplots(figsize=(13.4, 5.4))
    fig.subplots_adjust(left=0.025, right=0.985, top=0.98, bottom=0.04)
    ax.set_axis_off()

    def label(x, y, text, **kwargs):
        ax.text(x, y, text, transform=ax.transAxes, va="center", **kwargs)

    label(0.02, 0.93, f"같은 지점번호 {station_id}, 서로 다른 {changed}",
          fontsize=23, weight="bold", color=navy)
    label(0.02, 0.82, "기상청 관측지점정보 원자료에서 가져온 실제 이력 2행",
          fontsize=13, color=grey)

    fields = [
        ("지점번호", str(station_id), str(station_id), False),
        ("지점명", str(other["지점명"]), str(selected["지점명"]), name_changed),
        ("위도, 경도", format_coord(other), format_coord(selected), coord_changed),
        ("관측 시작일", format_date(other["시작일"]), format_date(selected["시작일"]), False),
        ("관측 종료일", format_date(other["종료일"]), format_date(selected["종료일"]), False),
    ]
    table = ax.table(
        cellText=[[f, a, b] for f, a, b, _ in fields],
        colLabels=["항목", "원자료의 다른 이력", "정제 후 대표 이력"],
        colWidths=[0.22, 0.39, 0.39],
        cellLoc="center", colLoc="center",
        bbox=[0.02, 0.18, 0.68, 0.55],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(12)
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor("white")
        if r == 0:
            cell.set_facecolor(teal if c == 2 else blue)
            cell.set_text_props(color="white", weight="bold")
        else:
            highlight = fields[r - 1][3] and c in (1, 2)
            cell.set_facecolor(pale if highlight else "#F3F5F8")
            cell.set_text_props(
                color=teal if highlight else navy,
                weight="bold" if highlight else "normal",
            )

    label(0.74, 0.66, "대표 이력을 고르는 기준",
          fontsize=15, weight="bold", color=teal)
    for y, line in [
        (0.54, "1   종료일 미기록은 정렬 시"),
        (0.47, "     2099-12-31로 처리"),
        (0.37, "2   종료일이 2015년 이전인 행 제외"),
        (0.27, "3   종료일이 가장 늦은 행 선택"),
        (0.20, "     동률이면 시작일이 늦은 행 선택"),
    ]:
        label(0.74, y, line, fontsize=11.5, color=navy)

    label(0.02, 0.075,
          "같은 지점번호에 좌표를 하나만 연결하도록, 공간보간 전에 지점별 대표 이력을 정했다.",
          fontsize=13, weight="bold", color=navy)

    save_figure(fig, "05_정합성 불일치 예제.png")


plot_station_history_example()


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

    fig, ax = plt.subplots(figsize=(8, 6.2))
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

#%% 발표자료용 MLP + OLS 회귀분석
import statsmodels.api as sm

inputs = site_weather['MLP'][common_cols].copy()
inputs = inputs.fillna(inputs.loc[train_sample].median())

X_ols = pd.concat([
    inputs,
    plant_sample[time_cols],
    generator_dummies.loc[plant_sample.index]
], axis=1)

X_ols = sm.add_constant(X_ols, has_constant='add')

ols_res = sm.OLS(
    plant_sample.loc[train_sample, '발전량'],
    X_ols.loc[train_sample]
).fit()

print('=== MLP + OLS Regression Summary ===')
print(ols_res.summary())

# 결과 저장
(fig_dir / '12_MLP_OLS_Summary.txt').write_text(
    ols_res.summary().as_text(),
    encoding='utf-8'
)
#%% 발표자료용 발전기별 잔차 저장
df_res = plant_sample.loc[val_sample, [
    '발전기명', '설비용량(kW)'
]].copy()

df_res['Residual'] = residuals['MLP', 'LGBM']
df_res['Normalized Residual'] = (
    df_res['Residual'] / df_res['설비용량(kW)'] * 100
)

for col, unit, filename in [
    ('Residual', 'kWh', '12_발전기별_잔차.png'),
    ('Normalized Residual', '%', '12_발전기별_정규화잔차.png')
]:
    fig, ax = plt.subplots(
        figsize=(12, 5), layout='constrained'
    )

    df_res.boxplot(
        column=col, by='발전기명', ax=ax
    )

    ax.axhline(0, color='gray', linestyle='--')
    ax.set(
        title=f'MLP + LGBM : {col}',
        xlabel='',
        ylabel=f'{col} ({unit})'
    )

    fig.suptitle('')
    plt.xticks(rotation=15)

    save_figure(fig, filename)
    
#%% EDA. 평균 일사량 공간 분포
import contextily as ctx

mean_solar = (
    observed.loc[observed['일시'].dt.year.between(2022, 2024)]
    .groupby('지점')['일사(MJ/m2)']
    .mean()
    .rename('평균일사량')
)

solar_meta = (
    station_meta[['위도', '경도']]
    .join(mean_solar)
    .dropna(subset=['평균일사량'])
    .copy()
)

# 극단적으로 낮은 평균 일사량 관측소 분리
low = solar_meta[solar_meta['평균일사량'] < 0.1]
normal = solar_meta[solar_meta['평균일사량'] >= 0.1].copy()

print('평균 일사량 분포')
print(solar_meta['평균일사량'].describe())

print('\n확인 필요 관측소')
print(low)

# 점 크기 Min-Max Scaling
vmin = normal['평균일사량'].min()
vmax = normal['평균일사량'].max()

min_size, max_size = 20, 350

normal['marker_size'] = (
    min_size
    + (max_size - min_size)
    * (normal['평균일사량'] - vmin) / (vmax - vmin)
)

# 시각화
fig, ax = plt.subplots(figsize=(8, 9),
                       layout='constrained')

sc = ax.scatter(
    normal['경도'],
    normal['위도'],
    s=normal['marker_size'],
    c=normal['평균일사량'],
    cmap='YlOrRd',
    vmin=vmin,
    vmax=vmax,
    edgecolors='black',
    linewidths=.5,
    alpha=.85,
    zorder=3
)

# 확인이 필요한 관측소 별도 표시
ax.scatter(
    low['경도'],
    low['위도'],
    s=30,
    marker='x',
    color='gray',
    label='평균 일사량 0.1 미만',
    zorder=4
)

ax.set_xlim(124.3, 131.8)
ax.set_ylim(32.8, 38.8)

ctx.add_basemap(
    ax,
    crs='EPSG:4326',
    source=ctx.providers.Esri.WorldGrayCanvas,
    zoom=7
)

cbar = fig.colorbar(sc, ax=ax, shrink=.75)
cbar.set_label('평균 일사량 (MJ/m²)')

ax.set_title('관측소별 평균 일사량 공간 분포',
             fontsize=17, fontweight='bold')

ax.legend(loc='lower left')
ax.set_aspect(1 / np.cos(np.deg2rad(36)))
ax.set_axis_off()

plt.show()
#%% EDA. 발전기별 결측 현황 시각화
import matplotlib.dates as mdates
from matplotlib.patches import Patch

BAR_HEIGHT = 12  # 결측 직사각형의 시각적 두께

for name, df in target_clean.groupby('발전기명'):

    df = df.sort_values('날짜').set_index('날짜')
    mask = df[hour_cols].isna()

    # 결측 통계
    total = mask.size
    n_missing = mask.to_numpy().sum()
    ratio = n_missing / total * 100

    fig, ax = plt.subplots(figsize=(8, 6),
                           layout='constrained')

    # 결측이 존재하는 날짜만 추출
    missing_days = mask.loc[mask.any(axis=1)]

    # 연속된 결측 구간을 직사각형으로 표시
    for date, row in missing_days.iterrows():

        missing = row.to_numpy(dtype=int)

        diff = np.diff(np.r_[0, missing, 0])
        starts = np.where(diff == 1)[0]
        ends = np.where(diff == -1)[0]

        intervals = [
            (start + 0.5, end - start)
            for start, end in zip(starts, ends)
        ]

        ax.broken_barh(
            intervals,
            (mdates.date2num(date) - BAR_HEIGHT / 2, BAR_HEIGHT),
            facecolors='#E53935',
            edgecolors='none',
            zorder=3
        )

    # 배경 및 격자
    ax.set_facecolor('#F5F5F5')
    ax.grid(color='#DDDDDD', linewidth=.5, zorder=0)
    ax.set_axisbelow(True)

    # 시간 축
    ticks = [1, 4, 8, 12, 16, 20, 24]
    ax.set_xlim(0.5, 24.5)
    ax.set_xticks(ticks)
    ax.set_xticklabels([f'{h:02d}시' for h in ticks])

    # 날짜 축
    date_ticks = pd.DatetimeIndex([
        df.index.min(),
        *pd.date_range(df.index.min(), df.index.max(), freq='YS'),
        df.index.max()
    ]).unique().sort_values()

    ax.set_ylim(
        df.index.max() + pd.Timedelta(days=BAR_HEIGHT / 2),
        df.index.min() - pd.Timedelta(days=BAR_HEIGHT / 2)
    )
    ax.set_yticks(date_ticks)
    ax.yaxis.set_major_formatter(
        mdates.DateFormatter('%Y-%m-%d')
    )

    # 제목 및 결측 통계
    ax.set_title(
        f'{name} | 시간당 발전량 결측 현황',
        fontsize=16, fontweight='bold',
        loc='left', pad=30
    )

    ax.text(
        0, 1.02,
        f'전체 {total:,}개 시간 구간 중 '
        f'결측 {n_missing:,}개 ({ratio:.2f}%)',
        transform=ax.transAxes,
        fontsize=11
    )

    # 축 이름 및 범례
    ax.set_xlabel('발전량 집계 종료 시각 (24시 = 다음 날 00시)')
    ax.set_ylabel('날짜')

    ax.legend(
        handles=[
            Patch(facecolor='#F5F5F5', edgecolor='#DDDDDD',
                  label='실측값 있음'),
            Patch(facecolor='#E53935', label='결측')
        ],
        loc='upper right',
        ncol=2
    )

    save_figure(fig, f'06_{name}_결측현황.png')