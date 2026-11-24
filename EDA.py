# %% * 1. 환경 설정 및 기상 데이터 수직 통합
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

os.chdir('C:/Users/user/내 드라이브/01_Kumoh/01_3학년 2학기/데이터마이닝/Term Project')
plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False

weather_files = ['weather_220401_230331.csv', 'weather_20230401_20240331.csv', 'weather_20240401_20250331.csv',
                 'weather_20250401_20260331.csv','weather_20260401_20260630.csv']
weather_total = pd.concat([pd.read_csv(f, encoding='cp949', low_memory=False) for f in weather_files],ignore_index=True)
weather_total['일시'] = pd.to_datetime(weather_total['일시'])

#%% 1. Weather
# 1.1. 데이터 정합성
weather_total.columns
print([weather_total['지점명'].nunique() == weather_total['지점'].nunique()])

station = {i: df.sort_values('일시').copy() for i, df in weather_total.groupby('지점')}
meta_cols = ['지점', '지점명', '일시']
n_stns = weather_total['지점'].nunique()
summary = []

for col in weather_total.columns.drop(meta_cols, errors='ignore'):
    valid_stns = sum((col in df.columns) and df[col].notna().any() for df in station.values())
    summary.append({'보유지점수': valid_stns, '변수명': col})

summary_df = pd.DataFrame(summary).sort_values('보유지점수', ascending=False)
print(summary_df.to_string(index=False))
# 결과 : 기상값(97발전소 전부 존재), 일사량(67발전소 존재), 지중온도&인목관측(32발전소 존재)
#%%
target = pd.read_csv('target_한국동서발전(주)_태양광 발전량 데이터.csv', encoding='cp949')
target['발전기명'].unique()
target['위도'].unique(); target['경도'].unique()
meta = pd.read_csv('META_기상관측.csv', encoding='cp949')



meta_filtered = (meta[meta['지점'].isin(weather_total['지점'].unique())]
                 .drop_duplicates(subset=['지점'], keep='last')[['지점', '지점명', '위도', '경도']]
                 .reset_index(drop=True))
df = pd.merge(meta_filtered, weather_total)

plt.scatter(meta['경도'], meta['위도'], color='red', label='ASOS 관측소')
plt.scatter(target['위도'], target['경도'], color='blue', label='발전소(Target)')
plt.xlabel('경도 (Longitude)')
plt.ylabel('위도 (Latitude)')
plt.legend()
plt.show()


# %% * 2. Target 좌표 보정 및 일시 전처리
from sklearn.neighbors import NearestNeighbors

# * 위도/경도 안전하게 스왑 및 일시 변환
target['위도'], target['경도'] = target['경도'].copy(), target['위도'].copy()
target['일시'] = pd.to_datetime(target['일시'])

# * 발전기별 고유 좌표 추출
plant_meta = target[['발전기명', '위도', '경도']].drop_duplicates().reset_index(drop=True)

# %% * 3. k-NN 공간 보간 실행 (n=3, 변수 예시: 기온(°C))
n = 3
col = '기온(°C)'

# * 해당 기상 변수를 보유한 고유 관측소만 추출
valid_stns = df.dropna(subset=[col])['지점'].unique()
meta_sub = meta_filtered[meta_filtered['지점'].isin(valid_stns)].reset_index(drop=True)

# * NearestNeighbors 학습 및 발전소별 k개 인접 관측소 탐색
nn = NearestNeighbors(n_neighbors=n, metric='haversine')
nn.fit(np.radians(meta_sub[['위도', '경도']]))
dists, indices = nn.kneighbors(np.radians(plant_meta[['위도', '경도']]))

# * 역거리가중치(IDW) 계산 (n=1이면 자동으로 1-NN과 동일)
weights = 1.0 / (dists + 1e-6)**2
weights /= weights.sum(axis=1, keepdims=True)

# * 시계열 피벗 테이블에서 발전소별 k-NN 가중평균 산출
piv = df.pivot(index='일시', columns='지점', values=col)

knn_list = []
for i, row in plant_meta.iterrows():
    nn_stns = meta_sub.loc[indices[i], '지점'].values
    vals = piv[nn_stns].values
    w = weights[i]
    
    # * 특정 시점에 일부 관측소가 결측(NaN)이어도 유효 관측소만으로 가중치 재정규화
    valid_mask = ~np.isnan(vals)
    w_mat = np.where(valid_mask, w, 0.0)
    w_sum = w_mat.sum(axis=1)
    pred_val = np.where(w_sum > 0, np.nansum(vals * w_mat, axis=1) / np.maximum(w_sum, 1e-9), np.nan)
    
    knn_list.append(pd.DataFrame({'발전기명': row['발전기명'], '일시': piv.index, col: pred_val}))

knn_df = pd.concat(knn_list, ignore_index=True)

# * 원본 target에 보간된 기상 변수 병합
target = target.merge(knn_df, on=['발전기명', '일시'], how='left')
print(target[['발전기명', '일시', col]].dropna().head())