#%% 0. Config & Data Load
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
from pyproj import Transformer

os.chdir('C:/Users/user/내 드라이브/01_KIT/01_3학년 2학기/데이터마이닝/Term Project')

plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False

SEED = 42

weather_files = ['weather_220401_230331.csv', 'weather_20230401_20240331.csv', 'weather_20240401_20250331.csv',
                 'weather_20250401_20260331.csv', 'weather_20260401_20260630.csv', 'weather_20230331.csv', 
                 'weather_20240331.csv', 'weather_20250331.csv', 'weather_20260331.csv', 'weather_20260630.csv', 
                 'weather_20260301_20260331.csv']

weather_total = pd.concat([pd.read_csv(f, encoding='cp949', low_memory=False) for f in weather_files], ignore_index=True)

target = pd.read_csv('target_한국동서발전(주)_태양광 발전량 데이터.csv', encoding='cp949')
meta = pd.read_csv('META_기상관측.csv', encoding='cp949')

weather_total['일시'] = pd.to_datetime(weather_total['일시'])
weather_total = (weather_total.drop_duplicates(['지점', '일시'])
                             .sort_values(['지점', '일시'])
                             .reset_index(drop=True))
#%% 1-1. 데이터 정합성

meta = meta.drop_duplicates(subset=['지점']).copy()

target['설비용량(kW)'] = target['설비용량(MW)'] * 1000
target = target.drop(columns='설비용량(MW)')
target[['위도', '경도']] = target[['경도', '위도']].to_numpy()

cols = weather_total.columns
qc_dict = {cols[i - 1]: col for i, col in enumerate(cols) if 'QC플래그' in col and i > 0}
weather_observed = weather_total[['지점', '일시']].copy()

for val_col, qc_col in qc_dict.items():
    weather_observed[val_col] = (weather_total[val_col].notna() & ~weather_total[qc_col].isin([1, 9]))

#%% 1-2. QCFlag 기반 결측 처리

weather_total['period'] = np.select([weather_total['일시'].dt.year <= 2024, weather_total['일시'].dt.year == 2025],
                                    ['train', 'val'],  default='test')

rain_col = '강수량(mm)'
rain_qc = '강수량 QC플래그'

weather_total.loc[weather_total[rain_qc].isin([1, 9]), rain_col] = np.nan
rain_zero = (weather_total[rain_col].isna() & weather_total[rain_qc].isna())
weather_total.loc[rain_zero, rain_col] = 0

# 나머지 기상변수
for val_col, qc_col in qc_dict.items():

    if val_col == rain_col:
        continue

    is_obs = weather_total[val_col].notna()
    qc = weather_total[qc_col]

    obs_to_interp = is_obs & qc.isin([1, 9])
    miss_to_interp = (~is_obs) & qc.isin([0, 1])
    keep_nan = (~is_obs) & (~miss_to_interp)

    weather_total.loc[obs_to_interp, val_col] = np.nan

    weather_total[val_col] = (weather_total
                              .groupby(['지점', 'period'])[val_col]
                              .transform(lambda s: s.interpolate(method='linear', limit_area='inside')))
    weather_total.loc[keep_nan, val_col] = np.nan

weather_cols = list(qc_dict.keys())
weather_total = weather_total[['지점', '일시'] + weather_cols]
#%% 1-3. 발전량 데이터 Long Format
id_cols = ['날짜', '경도', '위도', '발전기명', '설비용량(kW)']
hour_cols = [f'{h:02d}시' for h in range(1, 25)]

target_long = target.melt(id_vars=id_cols, value_vars=hour_cols, var_name='시간', value_name='발전량')
target_long['시간'] = (target_long['시간'].str.replace('시', '').astype(int))
target_long['일시'] = (pd.to_datetime(target_long['날짜']) + pd.to_timedelta(target_long['시간'], unit='h'))
target_long = (target_long.drop(columns=['날짜', '시간']).sort_values(['발전기명', '일시']).reset_index(drop=True))

#%% 1-4. 기상자료 및 위치정보 병합

weather = weather_total.merge(
    meta[['지점', '경도', '위도']],
    on='지점',
    how='left',
    validate='many_to_one')

# 위경도 -> 평면 직각좌표(m)
transformer = Transformer.from_crs(
    'EPSG:4326',
    'EPSG:5179',
    always_xy=True)

weather['x'], weather['y'] = transformer.transform(
    weather['경도'].to_numpy(),
    weather['위도'].to_numpy())

target_long['x'], target_long['y'] = transformer.transform(
    target_long['경도'].to_numpy(),
    target_long['위도'].to_numpy())

print(weather.isna().mean())
print(target_long.isna().mean())
#%% 2-1. Spatial Split

station_meta = (
    weather[['지점', 'x', 'y']]
    .drop_duplicates('지점')
    .dropna()
    .set_index('지점')
    .sort_index())

rng = np.random.default_rng(SEED)
stn_ids = rng.permutation(station_meta.index.to_numpy())

train_stns = np.sort(stn_ids[:70])
val_stns = np.sort(stn_ids[70:])

plant_meta = (target_long[['경도', '위도', 'x', 'y']]
    .drop_duplicates()
    .reset_index(drop=True))

print('Train:', len(train_stns))
print('Validation:', len(val_stns))
print('Prediction:', len(plant_meta))

# 공간 분할 시각화
plt.figure(figsize=(8, 8))

plt.scatter(
    station_meta.loc[train_stns, 'x'],
    station_meta.loc[train_stns, 'y'],
    label='Train')

plt.scatter(
    station_meta.loc[val_stns, 'x'],
    station_meta.loc[val_stns, 'y'],
    label='Validation')

plt.scatter(
    plant_meta['x'], plant_meta['y'],
    marker='*', s=150, label='발전소')

plt.axis('equal')
plt.legend()
plt.show()
#%%
import matplotlib.pyplot as plt
import contextily as ctx

fig, ax = plt.subplots(figsize=(9, 9), dpi=300)

# 관측소
ax.scatter(station_meta['x'], station_meta['y'], c='#475569', s=50, alpha=0.75, 
           edgecolors='white', linewidth=0.7, label='관측소', zorder=2)

# 발전소
ax.scatter(plant_meta['x'], plant_meta['y'], c='#EF4444', s=100,
           edgecolors='#7F1D1D', linewidth=1.2, label='발전소', zorder=3)

ctx.add_basemap(ax, crs='EPSG:5179', source=ctx.providers.Esri.WorldGrayCanvas, alpha=0.85)

ax.set_axis_off()
ax.set_title('관측소 및 발전소 공간 분포 현황', fontsize=16, fontweight='bold', pad=15, color='#1E293B')

ax.legend(loc='upper right',frameon=True, facecolor='white',
          edgecolor='#CBD5E1', fontsize=11, markerscale=0.9, borderpad=0.8)

plt.tight_layout()
plt.savefig('figure/station_plant_distribution.png', dpi=300, bbox_inches='tight', facecolor='white')
plt.show()
#%% 2-2. Model Definition

def get_models():
    return {
        'OLS': LinearRegression(),
        '1NN': KNeighborsRegressor(n_neighbors=1),
        'DCT': DecisionTreeRegressor(random_state=SEED),
        'SLP': MLPRegressor(
            hidden_layer_sizes=(),
            activation='identity',
            solver='lbfgs',
            alpha=0,
            max_iter=500,
            random_state=SEED)
    }
#%% 2-3. Spatial Interpolation

def spatial(X_train, Y_train, X_pred, model_name):

    # 두 공간 좌표에 동일한 스케일 적용
    # 1NN의 공간 거리 관계를 보존
    center = X_train.mean(axis=0)
    scale = 1000.0

    X_train = (X_train - center) / scale
    X_pred = (X_pred - center) / scale

    predictions = np.full(
        (Y_train.shape[0], len(X_pred)),
        np.nan
    )

    for i, y in enumerate(Y_train):

        valid = np.isfinite(y)

        if valid.sum() < 3:
            continue

        X = X_train[valid]
        y = y[valid]

        # 상수 반응변수 처리
        if np.ptp(y) == 0:
            predictions[i] = y[0]
            continue

        model = get_models()[model_name]

        # SLP 최적화 안정성을 위한 표준화
        if model_name == 'SLP':
            x_scaler = StandardScaler()
            X_fit = x_scaler.fit_transform(X)
            X_test = x_scaler.transform(X_pred)

            y_mean = y.mean()
            y_std = y.std()

            model.fit(X_fit, (y - y_mean) / y_std)

            predictions[i] = (
                model.predict(X_test) * y_std + y_mean
            )

        else:
            model.fit(X, y)
            predictions[i] = model.predict(X_pred)

    return predictions

#%% 2-4. Spatial Validation

X_train = station_meta.loc[train_stns, ['x', 'y']].to_numpy()
X_val = station_meta.loc[val_stns, ['x', 'y']].to_numpy()

weather_train_period = weather[weather['일시'].dt.year <= 2024]

spatial_scores = []

for col in weather_cols:
    piv = weather_train_period.pivot(index='일시', columns='지점', values=col)

    Y_train = piv.reindex(columns=train_stns).to_numpy()
    Y_val = piv.reindex(columns=val_stns).to_numpy()

    # 보간값이 아닌 실제 정상 관측값만 평가
    obs = weather_observed.pivot(index='일시', columns='지점', values=col)

    obs_mask = (obs
                .reindex(index=piv.index, columns=val_stns)
                .fillna(False)
                .to_numpy(dtype=bool))

    for model_name in get_models():

        pred = spatial(X_train, Y_train, X_val, model_name)

        mask = (np.isfinite(Y_val)  &  np.isfinite(pred)  &  obs_mask)

        if mask.sum() == 0:
            continue

        spatial_scores.append({
            '변수': col,
            '모델': model_name,
            'MAE': mean_absolute_error(Y_val[mask], pred[mask]),
            'RMSE': np.sqrt(mean_squared_error(Y_val[mask], pred[mask])),
            'N': mask.sum()})

spatial_result = pd.DataFrame(spatial_scores)

print(spatial_result.to_string(index=False))

best_spatial = (spatial_result
                .sort_values('MAE')
                .drop_duplicates('변수')
                .set_index('변수')['모델'])

print(best_spatial)

#%% 2-5. Spatial Model Comparison

spatial_mae = spatial_result.pivot(
    index='변수',
    columns='모델',
    values='MAE'
)

print(spatial_mae)

# 변수별 최소 MAE를 기준으로 상대오차 계산
relative_mae = spatial_mae.div(
    spatial_mae.min(axis=1).replace(0, np.nan),
    axis=0
)

plt.figure(figsize=(8, 8))

sns.heatmap(
    relative_mae,
    annot=True,
    fmt='.2f',
    cmap='Blues')

plt.title('Spatial Validation: Relative MAE')
plt.tight_layout()
plt.show()

#%% 2-6. Spatial Prediction

all_stns = station_meta.index.to_numpy()

X_all = station_meta.loc[
    all_stns, ['x', 'y']
].to_numpy()

X_plant = plant_meta[['x', 'y']].to_numpy()

for col, model_name in best_spatial.items():

    piv = weather.pivot(
        index='일시',
        columns='지점',
        values=col
    )

    Y_all = piv.reindex(columns=all_stns).to_numpy()

    pred = spatial(
        X_all, Y_all, X_plant, model_name
    )

    for i, row in plant_meta.iterrows():

        pred_series = pd.Series(
            pred[:, i],
            index=piv.index
        )

        mask = (
            target_long['경도'].eq(row['경도'])
            & target_long['위도'].eq(row['위도'])
        )

        target_long.loc[mask, col] = (
            target_long.loc[mask, '일시'].map(pred_series)
        )

target_long.to_csv(
    'step1_prediction.csv',
    index=False,
    encoding='utf-8-sig'
)
#%% 2-7. Memory Cleanup

import gc

# 원본 및 전처리 데이터
del weather_total
del weather_train_period, target, meta

# 공간 보간용 배열
del piv, Y_train, Y_val, Y_all
del X_train, X_val, X_all, X_plant
del pred, obs, obs_mask, mask, pred_series


gc.collect()

#%% 3-1. Temporal Feature Engineering

df = target_long.dropna(subset=['발전량']).copy()

hour = df['일시'].dt.hour
doy = df['일시'].dt.dayofyear - 1
year_length = np.where(df['일시'].dt.is_leap_year, 366, 365)

df['hour_sin'] = np.sin(2 * np.pi * hour / 24)
df['hour_cos'] = np.cos(2 * np.pi * hour / 24)

df['doy_sin'] = np.sin(2 * np.pi * doy / year_length)
df['doy_cos'] = np.cos(2 * np.pi * doy / year_length)

time_cols = [
    'hour_sin', 'hour_cos',
    'doy_sin', 'doy_cos'
]

feature_cols = (
    list(best_spatial.index)
    + time_cols
    + ['설비용량(kW)']
)

#%% 3-2. Temporal Split

train_df = df[df['일시'].dt.year <= 2024].copy()
val_df = df[df['일시'].dt.year == 2025].copy()
test_df = df[df['일시'].dt.year == 2026].copy()

# 학습 데이터에서 전부 결측인 변수 제외
feature_cols = [
    c for c in feature_cols
    if train_df[c].notna().any()
]

# 발전기 구분
X_train = pd.get_dummies(
    train_df[feature_cols + ['발전기명']],
    columns=['발전기명'],
    dtype=float
)

X_val = pd.get_dummies(
    val_df[feature_cols + ['발전기명']],
    columns=['발전기명'],
    dtype=float
).reindex(columns=X_train.columns, fill_value=0)

X_test = pd.get_dummies(
    test_df[feature_cols + ['발전기명']],
    columns=['발전기명'],
    dtype=float
).reindex(columns=X_train.columns, fill_value=0)

y_train = train_df['발전량'].to_numpy()
y_val = val_df['발전량'].to_numpy()
y_test = test_df['발전량'].to_numpy()

print('Train:', X_train.shape)
print('Validation:', X_val.shape)
print('Test:', X_test.shape)

#%% 3-3. Scaling & Imputation

# Train에서만 결측 대체값 계산
medians = X_train.median()

X_train = X_train.fillna(medians)
X_val = X_val.fillna(medians)
X_test = X_test.fillna(medians)

# 일반 연속형 변수만 표준화
# sin, cos 및 발전기 더미 변수는 유지
scale_cols = [
    c for c in feature_cols
    if c not in time_cols
]

scaler = StandardScaler()

X_train[scale_cols] = scaler.fit_transform(
    X_train[scale_cols]
)

X_val[scale_cols] = scaler.transform(
    X_val[scale_cols]
)

X_test[scale_cols] = scaler.transform(
    X_test[scale_cols]
)

#%% 3-4. Temporal Modeling

def temporal(X_train, y_train, X_pred, model_name):

    model = get_models()[model_name]

    if model_name == 'SLP':

        y_mean = y_train.mean()
        y_std = max(y_train.std(), 1e-8)

        model.fit(
            X_train,
            (y_train - y_mean) / y_std
        )

        pred = model.predict(X_pred) * y_std + y_mean

    else:

        model.fit(X_train, y_train)
        pred = model.predict(X_pred)

    # 발전량의 비음수 제약
    pred = np.clip(pred, 0, None)

    return model, pred


def evaluate(y_true, y_pred, capacity):

    return {
        'MAE': mean_absolute_error(y_true, y_pred),

        'RMSE': np.sqrt(mean_squared_error(
            y_true, y_pred
        )),

        'NMAE(%)': np.mean(
            np.abs(y_true - y_pred) / capacity
        ) * 100
    }


temporal_scores = []
temporal_models = {}
val_predictions = {}

capacity_val = val_df['설비용량(kW)'].to_numpy()

for model_name in get_models():

    model, pred = temporal(
        X_train, y_train, X_val, model_name
    )

    temporal_models[model_name] = model
    val_predictions[model_name] = pred

    temporal_scores.append({
        '모델': model_name,
        **evaluate(y_val, pred, capacity_val)
    })

temporal_result = (
    pd.DataFrame(temporal_scores)
    .sort_values('NMAE(%)')
)

print(temporal_result.to_string(index=False))

best_temporal = temporal_result.iloc[0]['모델']
print('Best Model:', best_temporal)

#%% 3-5. Test Evaluation

_, test_pred = temporal(
    X_train, y_train, X_test, best_temporal
)

capacity_test = test_df['설비용량(kW)'].to_numpy()

test_result = evaluate(
    y_test, test_pred, capacity_test
)

print('Best Model:', best_temporal)
print(pd.Series(test_result))

test_df['예측발전량'] = test_pred
test_df['잔차'] = (
    test_df['발전량'] - test_df['예측발전량']
)

test_df.to_csv(
    'step2_prediction.csv',
    index=False,
    encoding='utf-8-sig'
)

#%% 4-1. Temporal Model Comparison

fig, axes = plt.subplots(1, 3, figsize=(15, 4))

for ax, metric in zip(
    axes, ['MAE', 'RMSE', 'NMAE(%)']
):

    sns.barplot(
        data=temporal_result,
        x='모델',
        y=metric,
        ax=ax
    )

    ax.set_title(metric)

plt.tight_layout()
plt.show()
#%% 4-2. Validation Residual Analysis

# 모델 개선에는 Test가 아닌 Validation 사용
residual_df = val_df.copy()

residual_df['예측발전량'] = val_predictions[best_temporal]
residual_df['잔차'] = (
    residual_df['발전량'] - residual_df['예측발전량']
)

residual_df['hour'] = residual_df['일시'].dt.hour
residual_df['month'] = residual_df['일시'].dt.month

fig, axes = plt.subplots(1, 3, figsize=(16, 4))

sns.scatterplot(
    data=residual_df,
    x='예측발전량',
    y='잔차',
    alpha=0.1,
    ax=axes[0]
)

axes[0].axhline(0, color='red')

sns.boxplot(
    data=residual_df,
    x='hour',
    y='잔차',
    ax=axes[1]
)

sns.boxplot(
    data=residual_df,
    x='month',
    y='잔차',
    ax=axes[2]
)

plt.tight_layout()
plt.show()
#%% Advanced Model: Import

from sklearn.linear_model import (
    LinearRegression,
    GammaRegressor,
    TweedieRegressor
)
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from lightgbm import LGBMRegressor

from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler

#%% Advanced Model: Model Definition

def get_advanced_models(step, col=None):

    # GLM: 반응변수의 정의역에 따른 분포 설정
    if step == 2:
        glm = TweedieRegressor(
            power=1.5,
            link='log',
            alpha=0,
            max_iter=1000
        )

    elif col in ['일사(MJ/m2)', '강수량(mm)', '풍속(m/s)']:
        glm = TweedieRegressor(
            power=1.5,
            link='log',
            alpha=0,
            max_iter=1000
        )

    else:
        glm = LinearRegression()

    return {
        'GLM': glm,

        'SVR': SVR(
            kernel='rbf',
            C=1.0,
            epsilon=0.1,
            gamma='scale'
        ),

        'LGBM': LGBMRegressor(
            n_estimators=100,
            learning_rate=0.05,
            num_leaves=7 if step == 1 else 31,
            min_child_samples=5 if step == 1 else 20,
            random_state=SEED,
            verbosity=-1,
            n_jobs=1 if step == 1 else -1
        ),

        'MLP': MLPRegressor(
            hidden_layer_sizes=(32, 16),
            activation='relu',
            solver='lbfgs' if step == 1 else 'adam',
            alpha=0.0001,
            max_iter=500,
            random_state=SEED
        )
    }

#%% Step 1: Spatial Scaling

X_train = station_meta.loc[
    train_stns, ['x', 'y']
].to_numpy()

X_val = station_meta.loc[
    val_stns, ['x', 'y']
].to_numpy()

X_plant = plant_meta[['x', 'y']].to_numpy()

center = X_train.mean(axis=0)
scale = np.sqrt(np.var(X_train, axis=0).mean())

X_train = (X_train - center) / scale
X_val = (X_val - center) / scale
X_plant = (X_plant - center) / scale
#%% Step 1: Spatial Scaling

X_train = station_meta.loc[
    train_stns, ['x', 'y']
].to_numpy()

X_val = station_meta.loc[
    val_stns, ['x', 'y']
].to_numpy()

X_plant = plant_meta[['x', 'y']].to_numpy()

center = X_train.mean(axis=0)
scale = np.sqrt(np.var(X_train, axis=0).mean())

X_train = (X_train - center) / scale
X_val = (X_val - center) / scale
X_plant = (X_plant - center) / scale
#%% Step 1: Advanced Spatial Function

def spatial_advanced(X_train, Y_train, X_pred, model_name, col):

    predictions = np.full(
        (Y_train.shape[0], len(X_pred)),
        np.nan
    )

    for i, y in enumerate(Y_train):

        valid = np.isfinite(y)

        if valid.sum() < 3:
            continue

        X = X_train[valid]
        y = y[valid]

        # 반응변수가 상수인 경우
        if np.ptp(y) == 0:
            predictions[i] = y[0]
            continue

        model = get_advanced_models(
            step=1, col=col
        )[model_name]

        # 반응변수 스케일링
        if model_name in ['SVR', 'MLP']:

            y_mean = y.mean()
            y_std = y.std()

            model.fit(X, (y - y_mean) / y_std)

            pred = model.predict(X_pred)
            pred = pred * y_std + y_mean

        else:

            model.fit(X, y)
            pred = model.predict(X_pred)

        predictions[i] = pred

    return predictions
#%% Step 1: Advanced Spatial Validation

weather_train_period = weather[
    weather['일시'].dt.year <= 2024
]

advanced_spatial_scores = []

for col in weather_cols:

    piv = weather_train_period.pivot(
        index='일시',
        columns='지점',
        values=col
    )

    Y_train = piv.reindex(
        columns=train_stns
    ).to_numpy()

    Y_val = piv.reindex(
        columns=val_stns
    ).to_numpy()

    obs = weather_observed.pivot(
        index='일시',
        columns='지점',
        values=col
    )

    obs_mask = (
        obs.reindex(index=piv.index, columns=val_stns)
        .fillna(False)
        .to_numpy(dtype=bool)
    )

    for model_name in get_advanced_models(step=1, col=col):

        pred = spatial_advanced(
            X_train,
            Y_train,
            X_val,
            model_name,
            col
        )

        mask = (
            np.isfinite(Y_val)
            & np.isfinite(pred)
            & obs_mask
        )

        if mask.sum() == 0:
            continue

        advanced_spatial_scores.append({
            '변수': col,
            '모델': model_name,
            'MAE': mean_absolute_error(
                Y_val[mask], pred[mask]
            ),
            'RMSE': np.sqrt(
                mean_squared_error(Y_val[mask], pred[mask])
            ),
            'N': mask.sum()
        })

        print(col, model_name, 'Complete')

advanced_spatial_result = pd.DataFrame(
    advanced_spatial_scores
)

print(advanced_spatial_result)
#%% Step 1: Model Comparison

spatial_comparison = pd.concat([
    spatial_result.assign(Group='Baseline'),
    advanced_spatial_result.assign(Group='Advanced')
], ignore_index=True)

spatial_mae = spatial_comparison.pivot(
    index='변수',
    columns='모델',
    values='MAE'
)

model_order = [
    'OLS', '1NN', 'DCT', 'SLP',
    'GLM', 'SVR', 'LGBM', 'MLP'
]

spatial_mae = spatial_mae.reindex(columns=model_order)

relative_mae = spatial_mae.div(
    spatial_mae.min(axis=1).replace(0, np.nan),
    axis=0
)

plt.figure(figsize=(12, 10))

sns.heatmap(
    relative_mae,
    annot=True,
    fmt='.2f',
    cmap='Blues_r'
)

plt.axvline(4, color='black', linewidth=2)
plt.title('Spatial Model Comparison')
plt.tight_layout()
plt.show()
#%% Step 1: Best Model Selection

best_spatial = (
    spatial_comparison
    .sort_values('MAE')
    .drop_duplicates('변수')
    .set_index('변수')['모델']
)

print(best_spatial)

all_stns = station_meta.index.to_numpy()

X_all = station_meta.loc[
    all_stns, ['x', 'y']
].to_numpy()

X_all = (X_all - center) / scale

advanced_names = ['GLM', 'SVR', 'LGBM', 'MLP']

for col, model_name in best_spatial.items():

    piv = weather.pivot(
        index='일시',
        columns='지점',
        values=col
    )

    Y_all = piv.reindex(
        columns=all_stns
    ).to_numpy()

    if model_name in advanced_names:

        pred = spatial_advanced(
            X_all, Y_all, X_plant,
            model_name, col
        )

    else:

        pred = spatial(
            X_all, Y_all, X_plant,
            model_name
        )

    for i, row in plant_meta.iterrows():

        pred_series = pd.Series(
            pred[:, i],
            index=piv.index
        )

        mask = (
            target_long['경도'].eq(row['경도'])
            & target_long['위도'].eq(row['위도'])
        )

        target_long.loc[mask, col] = (
            target_long.loc[mask, '일시'].map(pred_series)
        )

target_long.to_csv(
    'step1_advanced_prediction.csv',
    index=False,
    encoding='utf-8-sig'
)
#%% Step 2: Advanced Temporal Function

def temporal_advanced(X_train, y_train, X_pred, model_name):

    model = get_advanced_models(step=2)[model_name]

    if model_name in ['SVR', 'MLP']:

        y_mean = y_train.mean()
        y_std = max(y_train.std(), 1e-8)

        model.fit(
            X_train,
            (y_train - y_mean) / y_std
        )

        pred = model.predict(X_pred)
        pred = pred * y_std + y_mean

    else:

        model.fit(X_train, y_train)
        pred = model.predict(X_pred)

    pred = np.clip(pred, 0, None)

    return model, pred
#%% Step 2: Advanced Temporal Validation

advanced_temporal_scores = []
advanced_temporal_models = {}
advanced_val_predictions = {}

capacity_val = val_df['설비용량(kW)'].to_numpy()

for model_name in get_advanced_models(step=2):

    model, pred = temporal_advanced(
        X_train,
        y_train,
        X_val,
        model_name
    )

    advanced_temporal_models[model_name] = model
    advanced_val_predictions[model_name] = pred

    advanced_temporal_scores.append({
        '모델': model_name,
        **evaluate(y_val, pred, capacity_val)
    })

    print(model_name, 'Complete')

advanced_temporal_result = pd.DataFrame(
    advanced_temporal_scores
).sort_values('NMAE(%)')

print(advanced_temporal_result)
#%% Step 2: Baseline Refit

temporal_scores = []
val_predictions = {}

for model_name in get_models():

    model, pred = temporal(
        X_train, y_train, X_val, model_name
    )

    val_predictions[model_name] = pred

    temporal_scores.append({
        '모델': model_name,
        **evaluate(y_val, pred, capacity_val)
    })

temporal_result = pd.DataFrame(temporal_scores)
#%% Step 2: Model Comparison

temporal_comparison = pd.concat([
    temporal_result.assign(Group='Baseline'),
    advanced_temporal_result.assign(Group='Advanced')
], ignore_index=True)

print(
    temporal_comparison
    .sort_values('NMAE(%)')
    .to_string(index=False)
)

fig, axes = plt.subplots(1, 3, figsize=(16, 5))

for ax, metric in zip(
    axes, ['MAE', 'RMSE', 'NMAE(%)']
):

    sns.barplot(
        data=temporal_comparison,
        x='모델',
        y=metric,
        hue='Group',
        order=model_order,
        dodge=False,
        ax=ax
    )

    ax.set_title(metric)
    ax.tick_params(axis='x', rotation=45)

plt.tight_layout()
plt.show()
#%% Model Improvement

pairs = [
    ('OLS', 'GLM'),
    ('1NN', 'SVR'),
    ('DCT', 'LGBM'),
    ('SLP', 'MLP')
]

scores = temporal_comparison.set_index('모델')

improvement = []

for base, adv in pairs:

    base_score = scores.loc[base, 'NMAE(%)']
    adv_score = scores.loc[adv, 'NMAE(%)']

    improvement.append({
        'Baseline': base,
        'Advanced': adv,
        'Baseline NMAE': base_score,
        'Advanced NMAE': adv_score,
        '개선율(%)': (
            (base_score - adv_score) / base_score * 100
            if base_score > 0 else np.nan
        )
    })

improvement_df = pd.DataFrame(improvement)

print(improvement_df.to_string(index=False))