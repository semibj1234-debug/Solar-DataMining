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

#%%
target = pd.read_csv('target_한국동서발전(주)_태양광 발전량 데이터.csv', encoding='cp949')
target['발전기명'].unique()
target['위도'].unique(); target['경도'].unique()
meta = pd.read_csv('META_기상관측.csv', encoding='cp949')

plt.scatter(meta['경도'], meta['위도'], color='red', label='ASOS 관측소')
plt.scatter(target['위도'], target['경도'], color='blue', label='발전소(Target)')
plt.xlabel('경도 (Longitude)')
plt.ylabel('위도 (Latitude)')
plt.legend()
plt.show()