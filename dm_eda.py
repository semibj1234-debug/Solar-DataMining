# %% * 1. 환경 설정 및 기상 데이터 수직 통합
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

os.chdir('C:/Users/user/내 드라이브/01_Kumoh/01_3학년 2학기/데이터마이닝/Term Project')
plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False

#%% 1.1 Weather
weather_files = ['weather_220401_230331.csv', 'weather_20230401_20240331.csv', 'weather_20240401_20250331.csv',
                 'weather_20250401_20260331.csv', 'weather_20260401_20260630.csv']
weather_total = pd.concat([pd.read_csv(f, encoding='cp949', low_memory=False) for f in weather_files], ignore_index=True)
weather_total['일시'] = pd.to_datetime(weather_total['일시'])

weather_total.info()
# 정합성 검사

weather_total['지점명'].nunique() - weather_total['지점'].nunique() 
# 결론 : 지점명 = 지점

qc_map = {'기온(°C)': '기온 QC플래그', '강수량(mm)': '강수량 QC플래그', '풍속(m/s)': '풍속 QC플래그',
          '풍향(16방위)': '풍향 QC플래그', '습도(%)': '습도 QC플래그', '현지기압(hPa)': '현지기압 QC플래그',
          '해면기압(hPa)': '해면기압 QC플래그', '일조(hr)': '일조 QC플래그', '일사(MJ/m2)': '일사 QC플래그',
          '지면온도(°C)': '지면온도 QC플래그'}
for val_col, qc_col in qc_map.items():
    qcflag_na = 1 - weather_total[qc_col].isna().mean()
    sensor_na = weather_total[val_col].isna().mean()

    print(f"[{qc_col}] : {weather_total[qc_col].unique()} | 비결측비율: {qcflag_na:.4f}| 결측비율: {sensor_na:.4f}")
# 결론 : 센서와 센서QC 관계가 비일관적이다.

for val_col, qc_col in qc_map.items():
    print(f"\n[{val_col}]")
    print(pd.crosstab(weather_total[val_col].isna(), weather_total[qc_col].fillna("NaN"), normalize="all"))
# 결론 : [관측&0=정상. 관측&1=이상. 관측&9=보간됨. 관측&NaN=정상.
#        결측&0=결측. 결측&1=삭제됨. 결측&9=결측. 결측&NaN=결측/강수량은0.]

temp = {i: df.sort_values('일시').copy() for i, df in weather_total.groupby('지점')
}



# 기온(62), 일조(29), 일사(19)







outer_map =  {'기온(°C)': '기온 QC플래그', '현지기압(hPa)': '현지기압 QC플래그', '일조(hr)': '일조 QC플래그', '일사(MJ/m2)': '일사 QC플래그'}
fig, axes = plt.subplots(2, 2, figsize=(16, 18))
for ax, (val_col, qc_col) in zip(axes.flat, outer_map.items()):
    err_rows = weather_total[(weather_total[qc_col] == 1) & weather_total[val_col].notna()]
    target_stn = err_rows['지점'].iloc[0] if len(err_rows) > 0 else weather_total['지점'].iloc[0]
    center_t = err_rows['일시'].iloc[0] if len(err_rows) > 0 else weather_total['일시'].iloc[72]
    
    sub = weather_total[(weather_total['지점'] == target_stn) &
                        (weather_total['일시'].between(center_t - pd.Timedelta(hours=72), center_t + pd.Timedelta(hours=72)))].sort_values('일시')
    sub_err = sub[sub[qc_col] == 1]
    
    ax.plot(sub['일시'], sub[val_col], label='정상 관측치', color='steelblue', linewidth=1.2, marker='.', markersize=4)
    ax.scatter(sub_err['일시'], sub_err[val_col], label='QC=1 이상치', color='red', s=45, zorder=5)
    ax.set_title(f"{val_col} | 지점:{target_stn} | 이상치 {len(err_rows)}개 ({center_t:%Y-%m-%d})")
    ax.tick_params(axis='x', rotation=25)
    ax.legend(loc='upper right')
plt.tight_layout()
plt.show()
# 결론 : [기온:이미 처리 완료, 현지기압:정상 추세, 일조/일사 : 0으로 통일]

# 결론 : QC Flag 삭제 가능
sensor_drop_cols = ['지면상태(지면상태코드)', '3시간신적설(cm)', '5cm 지중온도(°C)', '10cm 지중온도(°C)', '20cm 지중온도(°C)', '30cm 지중온도(°C)']
for c in sensor_drop_cols:
    valid_ratio = 1 - weather_total[c].isna().mean()
    print(f"[{c}] 비결측비율: {valid_ratio:.4f}")
stats = weather_total.loc[weather_total['5cm 지중온도(°C)'].notna(), '일시']
plt.plot(stats.index, stats.values)
plt.show()

# 결론 : 
weather_total = weather_total.drop(columns=[c for c in val_cols + sensor_drop_cols if c in weather_total.columns])
weather_total = weather_total.drop_duplicates(subset=['지점', '일시']).reset_index(drop=True)

# %% 1.2. Target
target_df = pd.read_csv('target_한국동서발전(주)_태양광 발전량 데이터.csv', encoding='cp949')
meta_df = pd.read_csv('META_기상관측.csv', encoding='cp949')

id_cols = ['날짜', '설비용량(MW)', '위도', '경도', '발전기명']
hour_cols = [c for c in target_df.columns if '시' in c]
target_long = pd.melt(
    target_df, id_vars=id_cols, value_vars=hour_cols, var_name='시간대', value_name='발전량(kWh)'
)

target_long[['위도', '경도']] = target_long[['경도', '위도']].apply(pd.to_numeric, errors='coerce')
unit_scale = np.where(pd.to_numeric(target_long['발전량(kWh)'], errors='coerce').max() < 100, 1000.0, 1.0)
target_long['발전량(kWh)'] = pd.to_numeric(target_long['발전량(kWh)'], errors='coerce') * unit_scale
target_long['이용률'] = target_long['발전량(kWh)'] / (target_long['설비용량(MW)'] * 1000.0)

target_long['hour_num'] = target_long['시간대'].str.replace('시', '').astype(int)
target_long['시각_0_23'] = target_long['hour_num'] - 1
target_long['일시_dt'] = pd.to_datetime(target_long['날짜']) + pd.to_timedelta(target_long['hour_num'], unit='h')
target_long['일시'] = target_long['일시_dt'].dt.strftime('%Y-%m-%d %H:00')

start_dt = pd.to_datetime('2022-04-01 01:00')
end_dt = pd.to_datetime('2026-07-01 00:00')
target_long = target_long[(target_long['일시_dt'] >= start_dt) & (target_long['일시_dt'] <= end_dt)].copy()

# %% * 3. Haversine 거리 행렬 산출 및 센서 분리형 공간 보간(IDW)
meta_df['위도'] = pd.to_numeric(meta_df['위도'], errors='coerce')
meta_df['경도'] = pd.to_numeric(meta_df['경도'], errors='coerce')
active_ids = weather_total['지점'].unique()
meta_clean = meta_df[meta_df['지점'].isin(active_ids)].dropna(subset=['위도', '경도'])
meta_clean = meta_clean.drop_duplicates(subset=['지점']).reset_index(drop=True)

solar_valid_ratio = weather_total.groupby('지점')['일사(MJ/m2)'].apply(lambda s: s.notna().mean())
solar_ids = solar_valid_ratio[solar_valid_ratio > 0.05].index
meta_solar = meta_clean[meta_clean['지점'].isin(solar_ids)].reset_index(drop=True)

plants = target_long[['발전기명', '위도', '경도']].drop_duplicates().reset_index(drop=True)
p_rad = np.radians(plants[['위도', '경도']].values)[:, None, :]
a_rad = np.radians(meta_clean[['위도', '경도']].values)[None, :, :]
dlat_a = a_rad[:, :, 0] - p_rad[:, :, 0]
dlon_a = a_rad[:, :, 1] - p_rad[:, :, 1]
h_a = np.sin(dlat_a / 2) ** 2 + np.cos(p_rad[:, :, 0]) * np.cos(a_rad[:, :, 0]) * np.sin(dlon_a / 2) ** 2
dist_all = 2 * 6371.0 * np.arcsin(np.sqrt(h_a))

s_rad = np.radians(meta_solar[['위도', '경도']].values)[None, :, :]
dlat_s = s_rad[:, :, 0] - p_rad[:, :, 0]
dlon_s = s_rad[:, :, 1] - p_rad[:, :, 1]
h_s = np.sin(dlat_s / 2) ** 2 + np.cos(p_rad[:, :, 0]) * np.cos(s_rad[:, :, 0]) * np.sin(dlon_s / 2) ** 2
dist_solar = 2 * 6371.0 * np.arcsin(np.sqrt(h_s))

# * 3.1 이산형 변수(강수량, 적설) 및 최근접 관측소 거리(1-NN) 매핑
nn1_idx = np.argmin(dist_all, axis=1)
plants['최근접지점'] = meta_clean.iloc[nn1_idx]['지점'].values
plants['최근접지점명'] = meta_clean.iloc[nn1_idx]['지점명'].values
plants['최근접관측소거리(km)'] = np.round(dist_all[np.arange(len(plants)), nn1_idx], 2)

nn1_solar_idx = np.argmin(dist_solar, axis=1)
plants['최근접일사관측소거리(km)'] = np.round(dist_solar[np.arange(len(plants)), nn1_solar_idx], 2)

discrete_cols = [c for c in ['강수량(mm)', '적설(cm)'] if c in weather_total.columns]
merged_df = target_long.merge(
    plants[['발전기명', '최근접지점', '최근접지점명', '최근접관측소거리(km)', '최근접일사관측소거리(km)']],
    on='발전기명',
    how='left',
)
merged_df = merged_df.merge(
    weather_total[['일시', '지점'] + discrete_cols],
    left_on=['일시', '최근접지점'],
    right_on=['일시', '지점'],
    how='left',
).drop(columns=['지점'])

# * 3.2 연속형 일반 기상 변수 IDW (k=3, p=2) 및 공간 표준편차 산출
k_top = 3
top3_all_idx = np.argsort(dist_all, axis=1)[:, :k_top]
top3_all_dist = np.take_along_axis(dist_all, top3_all_idx, axis=1)
top3_all_w = 1.0 / (np.maximum(top3_all_dist, 0.1) ** 2)

w_all_df = pd.DataFrame({
    '발전기명': np.repeat(plants['발전기명'].values, k_top),
    '지점': meta_clean.iloc[top3_all_idx.ravel()]['지점'].values,
    'w': top3_all_w.ravel(),
})
exclude_cols = {'지점', '지점명', '일시'} | set(discrete_cols) | {'일사(MJ/m2)', '일조(hr)'}
cont_cols = [c for c in weather_total.select_dtypes(include=[np.number]).columns if c not in exclude_cols]

sub_all = w_all_df.merge(weather_total[['일시', '지점'] + cont_cols], on='지점', how='inner')
w_vals = sub_all[cont_cols].mul(sub_all['w'], axis=0)
w_mask = sub_all[cont_cols].notna().mul(sub_all['w'], axis=0)
w_vals[['발전기명', '일시']] = sub_all[['발전기명', '일시']]
w_mask[['발전기명', '일시']] = sub_all[['발전기명', '일시']]

idw_all = w_vals.groupby(['발전기명', '일시'])[cont_cols].sum() / w_mask.groupby(['발전기명', '일시'])[cont_cols].sum()
idw_all = idw_all.reset_index()
temp_std = sub_all.groupby(['발전기명', '일시'])['기온(°C)'].std().reset_index(name='기온_공간표준편차')
idw_all = idw_all.merge(temp_std, on=['발전기명', '일시'], how='left')

# * 3.3 일사·일조 센서 필터링 IDW (k=3, p=2) 및 공간 표준편차 산출
top3_sol_idx = np.argsort(dist_solar, axis=1)[:, :k_top]
top3_sol_dist = np.take_along_axis(dist_solar, top3_sol_idx, axis=1)
top3_sol_w = 1.0 / (np.maximum(top3_sol_dist, 0.1) ** 2)

w_sol_df = pd.DataFrame({
    '발전기명': np.repeat(plants['발전기명'].values, k_top),
    '지점': meta_solar.iloc[top3_sol_idx.ravel()]['지점'].values,
    'w': top3_sol_w.ravel(),
})
solar_cols = [c for c in ['일사(MJ/m2)', '일조(hr)'] if c in weather_total.columns]

sub_sol = w_sol_df.merge(weather_total[['일시', '지점'] + solar_cols], on='지점', how='inner')
ws_vals = sub_sol[solar_cols].mul(sub_sol['w'], axis=0)
ws_mask = sub_sol[solar_cols].notna().mul(sub_sol['w'], axis=0)
ws_vals[['발전기명', '일시']] = sub_sol[['발전기명', '일시']]
ws_mask[['발전기명', '일시']] = sub_sol[['발전기명', '일시']]

idw_sol = ws_vals.groupby(['발전기명', '일시'])[solar_cols].sum() / ws_mask.groupby(['발전기명', '일시'])[solar_cols].sum()
idw_sol = idw_sol.reset_index()
sol_std = sub_sol.groupby(['발전기명', '일시'])['일사(MJ/m2)'].std().reset_index(name='일사_공간표준편차')
idw_sol = idw_sol.merge(sol_std, on=['발전기명', '일시'], how='left')

merged_df = merged_df.merge(idw_all, on=['발전기명', '일시'], how='left')
merged_df = merged_df.merge(idw_sol, on=['발전기명', '일시'], how='left')

# %% * 4. 도메인 기반 결측치 정제(야간 일사 0 대치 및 단방향 시계열 보간)
df_cleaned = merged_df.sort_values(by=['발전기명', '일시_dt']).reset_index(drop=True)
df_cleaned = df_cleaned.dropna(subset=['발전량(kWh)']).reset_index(drop=True)
df_cleaned[discrete_cols] = df_cleaned[discrete_cols].fillna(0.0)

night_mask = df_cleaned['hour_num'].isin([21, 22, 23, 24, 1, 2, 3, 4, 5])
df_cleaned.loc[night_mask, solar_cols] = df_cleaned.loc[night_mask, solar_cols].fillna(0.0)
df_cleaned[solar_cols] = df_cleaned.groupby('발전기명')[solar_cols].transform(
    lambda s: s.interpolate(method='linear', limit=3, limit_direction='forward').fillna(0.0)
)

spatial_std_cols = ['기온_공간표준편차', '일사_공간표준편차']
df_cleaned[spatial_std_cols] = df_cleaned[spatial_std_cols].fillna(0.0)
df_cleaned[cont_cols] = df_cleaned.groupby('발전기명')[cont_cols].transform(
    lambda s: s.interpolate(method='linear', limit=6, limit_direction='forward').ffill().bfill()
)
df_cleaned = df_cleaned.drop(columns=['일시_dt'])

print(f"최종 정제 데이터 크기: {df_cleaned.shape[0]:,}행 x {df_cleaned.shape[1]}열")
print(f"잔여 결측치 총 개수: {df_cleaned.isnull().sum().sum()}개")
df_cleaned.to_csv('Solar_Weather_Master_Table.csv', index=False, encoding='utf-8-sig')

# %% * 5. 탐색적 데이터 분석(EDA) 시각화 및 동해 발전소 0 비율 비교
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
sns.histplot(df_cleaned['발전량(kWh)'], bins=50, kde=True, color='orange', ax=axes[0])
axes[0].set_title('태양광 발전량(kWh) 분포')
sns.histplot(df_cleaned['이용률'], bins=50, kde=True, color='steelblue', ax=axes[1])
axes[1].set_title('설비용량 정규화 이용률 분포')
plt.tight_layout()
plt.show()

df_cleaned['년월'] = pd.to_datetime(df_cleaned['일시']).dt.to_period('M').astype(str)
monthly_trend = df_cleaned.groupby('년월')[['발전량(kWh)', '이용률']].mean().reset_index()

plt.figure(figsize=(14, 5))
plt.plot(monthly_trend['년월'], monthly_trend['이용률'], marker='o', color='green', linewidth=2)
plt.title('월별 평균 태양광 이용률 추이')
plt.xlabel('년월')
plt.ylabel('평균 이용률')
plt.xticks(rotation=45)
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()
plt.show()
df_cleaned = df_cleaned.drop(columns=['년월'])

hourly_trend = df_cleaned.groupby('시각_0_23')[['발전량(kWh)', '이용률']].mean().reset_index()
plt.figure(figsize=(10, 5))
sns.barplot(data=hourly_trend, x='시각_0_23', y='이용률', color='skyblue')
plt.title('시간대별(0~23시) 평균 이용률')
plt.xlabel('시간 (0~23시)')
plt.ylabel('평균 이용률')
plt.grid(axis='y', linestyle='--', alpha=0.6)
plt.tight_layout()
plt.show()

corr_candidates = [
    '이용률', '발전량(kWh)', '기온(°C)', '풍속(m/s)', '습도(%)',
    '일사(MJ/m2)', '일조(hr)', '전운량(10분위)', '현지기압(hPa)',
    '일사_공간표준편차', '기온_공간표준편차',
]
corr_cols = [c for c in corr_candidates if c in df_cleaned.columns]
plt.figure(figsize=(11, 8))
sns.heatmap(df_cleaned[corr_cols].corr(), annot=True, cmap='coolwarm', fmt='.2f', linewidths=0.5)
plt.title('주요 기상·공간 불확실성 변수와 이용률 간 상관관계 히트맵')
plt.tight_layout()
plt.show()

sample_df = df_cleaned.sample(n=min(5000, len(df_cleaned)), random_state=42)
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
sns.scatterplot(data=sample_df, x='일사(MJ/m2)', y='이용률', alpha=0.4, color='coral', ax=axes[0])
axes[0].set_title('일사(MJ/m2) vs 이용률 산점도')
axes[0].grid(True, linestyle='--', alpha=0.5)
sns.scatterplot(data=sample_df, x='기온(°C)', y='이용률', alpha=0.4, color='teal', ax=axes[1])
axes[1].set_title('기온(°C) vs 이용률 산점도')
axes[1].grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()

is_donghae = df_cleaned['발전기명'].astype(str).str.contains('동해')
zero_all = (df_cleaned['발전량(kWh)'] == 0).groupby(df_cleaned['시각_0_23']).mean() * 100
zero_no_dh = (
    (df_cleaned.loc[~is_donghae, '발전량(kWh)'] == 0)
    .groupby(df_cleaned.loc[~is_donghae, '시각_0_23'])
    .mean() * 100
)
zero_ratio_df = pd.DataFrame({
    '동해_포함_0비율(%)': zero_all.round(2),
    '동해_제외_0비율(%)': zero_no_dh.round(2),
    '차이(%p)': (zero_all - zero_no_dh).round(2),
})
zero_ratio_df.index.name = '시간(0~23시)'
print(zero_ratio_df)