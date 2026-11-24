import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

os.chdir('C:/Users/user/내 드라이브/01_Kumoh/01_3학년 2학기/데이터마이닝/Term Project')
plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False

weather_files = ['weather_220401_230331.csv', 'weather_20230401_20240331.csv', 'weather_20240401_20250331.csv',
                 'weather_20250401_20260331.csv','weather_20260401_20260630.csv', 'weather_20230331.csv', 
                 'weather_20240331.csv', 'weather_20250331.csv', 'weather_20260331.csv', 'weather_20260630.csv',
                 'weather_20260301_20260331.csv']
weather_total = pd.concat([pd.read_csv(f, encoding='cp949', low_memory=False) for f in weather_files],ignore_index=True)
target = pd.read_csv('target_한국동서발전(주)_태양광 발전량 데이터.csv', encoding='cp949')
meta = pd.read_csv('META_기상관측.csv', encoding='cp949')

weather_total['일시'] = pd.to_datetime(weather_total['일시'])

weather_total = weather_total.sort_values(['지점', '일시'])
weather_total = (weather_total.drop_duplicates(subset=['지점', '일시']).sort_values(['지점', '일시'])
                 .reset_index(drop=True))
weather_total.to_csv('weather_total.csv', encoding="utf-8-sig")
#%% 1. 데이터 정합성
print([weather_total['지점명'].nunique() == weather_total['지점'].nunique()])
print([meta['지점명'].nunique() == meta['지점'].nunique()])
s = meta.groupby('지점')['지점명'].nunique()
print(meta[meta['지점'].isin(s[s > 1].index)][['지점', '지점명', '시작일']].drop_duplicates())
# 결론 : 지점을 기준으로 사용

for c in target.columns:
    print(target[c].describe())
    print(target[c].nunique())
# 결론1 : 설비용량(MW) => 설비용량(kMW)
# 결론2 : 위경도 혼용
# 결론3 : 5개 발전기 존재, 3기 위치 동일, 4개 설비용량

station = {i: df.sort_values('일시').copy() for i, df in weather_total.groupby('지점')}
meta_cols = ['지점', '일시']
n_stns = weather_total['지점'].nunique()
summary = []
for col in weather_total.columns.drop(meta_cols, errors='ignore'):
    valid_stns = sum((col in df.columns) and df[col].notna().any() for df in station.values())
    summary.append({'보유지점수': valid_stns, '변수명': col})
summary_df = pd.DataFrame(summary).sort_values('보유지점수', ascending=False)
print(summary_df.to_string(index=False))
# 결과 : 기상값(97발전소 전부 존재), 일사량(67발전소 존재), 지중온도&인목관측(32발전소 존재)

cols = weather_total.columns
qc_dict = {cols[i - 1]: col for i, col in enumerate(cols) if 'QC플래그' in col}
for val_col, qc_col in qc_dict.items():
    print(f"\n[{val_col}]")
    print(pd.crosstab(weather_total[val_col].isna(), weather_total[qc_col].fillna("NaN"), normalize="all"))
# 결과 : [관측0:정상, 관측1:보간, 관측9:보간, 관측Nan:정상
#        결측0:보간, 결측1:보간, 결측9:결측, 결측NaN:결측]
# 단 일사, 강수량 제외
#%%
meta = meta.drop_duplicates(subset=['지점'])

target['설비용량(kMW)'] = target['설비용량(MW)']*1000
target.drop('설비용량(MW)', axis=1, inplace=True)
temp = target['위도'].copy()
target['위도'], target['경도'] = target['경도'], temp

# * 0. 병합 파일 간 중복 일시 제거 및 지점·일시 순 정렬
weather_total = (
    weather_total.drop_duplicates(subset=['지점', '일시'])
    .sort_values(['지점', '일시'])
    .reset_index(drop=True)
)

# * 1. 강수량 처리 (비정상 QC=1 결측화 후 NaN -> 0 치환)
weather_total.loc[weather_total['강수량 QC플래그'] == 1, '강수량(mm)'] = np.nan
weather_total['강수량(mm)'] = weather_total['강수량(mm)'].fillna(0)

# * 2. QC 플래그 기반 지점별 선형보간 (97개 지점 전체 유지, 미관측 변수는 해당 지점만 NaN 유지)
cols = weather_total.columns
qc_dict = {cols[i - 1]: col for i, col in enumerate(cols) if 'QC플래그' in col and cols[i - 1] != '강수량(mm)'}

for val_col, qc_col in qc_dict.items():
    is_obs = weather_total[val_col].notna()
    qc = weather_total[qc_col]

    # * 보간 대상 및 결측 유지 대상 마스크 분리
    obs_to_interp = is_obs & qc.isin([1, 9])
    miss_to_interp = (~is_obs) & qc.isin([0, 1])
    keep_nan = (~is_obs) & (~miss_to_interp)

    # * 비정상 관측값 결측화 후 지점별 선형보간 (전부 NaN인 미관측 지점은 자동으로 NaN 유지)
    weather_total.loc[obs_to_interp, val_col] = np.nan
    weather_total[val_col] = weather_total.groupby('지점')[val_col].transform(
        lambda s: s.interpolate(method='linear')
    )

    # * 원래 결측이면서 QC가 9 또는 NaN이었던 행(미수집 및 야간 일사량 등)은 결측 유지
    weather_total.loc[keep_nan, val_col] = np.nan
weather_total.columns
weather_total = weather_total[list(qc_dict.keys()) + meta_cols]
#%% 2. 데이터 병합
id_cols = ['날짜', '경도', '위도', '발전기명', '설비용량(kMW)']
hour_cols = [f'{h:02d}시' for h in range(1, 25)]

target_long = target.melt(id_vars=id_cols, value_vars=hour_cols, var_name='시간', value_name='발전량')
target_long['시간'] = target_long['시간'].str.replace('시', '').astype(int)
target_long['일시'] = pd.to_datetime(target_long['날짜']) + pd.to_timedelta(target_long['시간'], unit='h')
target_long = target_long.drop(['날짜', '시간'], axis=1)
target_long = target_long.sort_values(['발전기명', '일시']).reset_index(drop=True)

use_meta = ['지점', '경도', '위도']
meta = meta[use_meta]
weather = pd.merge(weather_total, meta, on='지점', how='left')



#%%
from scipy.spatial.distance import cdist

def knn(weather, target, n, col):
    res = target.copy()

    valid_stns = weather.loc[weather[col].notna(), ['지점', '경도', '위도']].drop_duplicates('지점')
    stn_ids = valid_stns['지점'].values
    stn_coords = np.radians(valid_stns[['위도', '경도']].values)

    piv = weather[weather['지점'].isin(stn_ids)].pivot(index='일시', columns='지점', values=col)
    piv = piv.reindex(columns=stn_ids)

    uniq_locs = res[['경도', '위도']].drop_duplicates().reset_index(drop=True)
    tgt_coords = np.radians(uniq_locs[['위도', '경도']].values)
    dists = cdist(tgt_coords, stn_coords, metric='euclidean') * 6371.0

    for i, row in uniq_locs.iterrows():
        nn_idx = np.argsort(dists[i])[:n]
        nn_stns = stn_ids[nn_idx]
        w = 1.0 / np.maximum(dists[i, nn_idx], 1e-6)

        sub_vals = piv[nn_stns]
        valid_mask = sub_vals.notna().values
        weighted_sum = np.nansum(sub_vals.values * w, axis=1)
        weight_sum = np.sum(valid_mask * w, axis=1)
        interp_vals = np.where(weight_sum > 0, weighted_sum / weight_sum, np.nan)

        loc_series = pd.Series(interp_vals, index=piv.index)
        mask = (res['경도'] == row['경도']) & (res['위도'] == row['위도'])
        res.loc[mask, f'{col}_knn{n}'] = res.loc[mask, '일시'].map(loc_series)

    return res

# 예시
target_long = knn(weather, target_long, n=3, col='기온(°C)')
target_long = knn(weather, target_long, n=5, col='일사(MJ/m2)')

#%% 3. 피처 생성 및 LGBM 베이스라인

from sklearn.metrics import mean_absolute_error, mean_squared_error

# * 나머지 기상 변수 공간 보간 (기온, 일사량 제외)
other_cols = [c for c in qc_dict.keys() if c not in ['기온(°C)', '일사(MJ/m2)']]
for c in other_cols:
    target_long = knn(weather, target_long, n=3, col=c)

# * 파생 변수 생성 (시간 및 주기성 피처)
df = target_long.dropna(subset=['발전량']).copy()
df['month'] = df['일시'].dt.month
df['hour'] = df['일시'].dt.hour
df['dayofyear'] = df['일시'].dt.dayofyear
df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24.0)
df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24.0)
df['doy_sin'] = np.sin(2 * np.pi * df['dayofyear'] / 365.0)
df['doy_cos'] = np.cos(2 * np.pi * df['dayofyear'] / 365.0)
df['발전기명'] = df['발전기명'].astype('category')

#%%
import lightgbm as lgb
drop_cols = ['일시', '발전량']
feature_cols = [c for c in df.columns if c not in drop_cols]
split_dt = df['일시'].quantile(0.8)

train_df = df[df['일시'] < split_dt]
val_df = df[df['일시'] >= split_dt]

X_train, y_train = train_df[feature_cols], train_df['발전량']
X_val, y_val = val_df[feature_cols], val_df['발전량']

def temporal(ml)
model = lgb.LGBMRegressor(n_estimators=1000, learning_rate=0.05, num_leaves=31, random_state=42, n_jobs=-1)
model.fit(X_train, y_train, eval_set=[(X_val, y_val)], callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=100)])

preds = np.clip(model.predict(X_val), 0, None)
rmse = np.sqrt(mean_squared_error(y_val, preds))
mae = mean_absolute_error(y_val, preds)
nmae = np.mean(np.abs(y_val - preds) / val_df['설비용량(kMW)']) * 100

print(f"RMSE: {rmse:.4f} | MAE: {mae:.4f} | NMAE(%): {nmae:.4f}%")
imp_df = pd.DataFrame({'feature': feature_cols, 'importance': model.feature_importances_})
print(imp_df.sort_values('importance', ascending=False).head(10).to_string(index=False))
