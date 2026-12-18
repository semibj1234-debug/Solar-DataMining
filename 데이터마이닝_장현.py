import pandas as pd

df = pd.read_csv("OBS_AWS_TIM_20261023114102.csv", encoding='cp949')
meta = pd.read_csv("META_관측지점정보_20261023132321.csv", encoding='cp949')
df.info(), df.nunique(), meta.info(), meta.nunique()

df['일시'] = pd.to_datetime(df['일시'])
meta2 = meta[['지점', '지점명', '지점주소', '위도', '경도']]
meta2.drop_duplicates(subset='지점', inplace=True)

df['지점명'] = df['지점명'].replace('강북*', '강북')

df_ss = df.loc[df['일시'] == '2026-10-21 12:00:00']
df_ss = df_ss.merge(meta2, on=["지점", '지점명'], how='left')
df_ss.drop([120, 349], inplace=True)
df_ss.info()

import matplotlib.pyplot as plt
plt.scatter(df_ss['경도'], df_ss['위도'], c=df_ss['기온(°C)'], cmap='coolwarm')

#%%
df_lr = df_ss[['기온(°C)', '위도', '경도']]

X = df_lr.drop('기온(°C)', axis=1)
y = df_lr['기온(°C)']
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

import statsmodels.api as sm
X_train_ad, X_test_ad = sm.add_constant(X_train), sm.add_constant(X_test)
lr = sm.OLS(y_train, X_train_ad).fit()
y_pred = lr.predict(X_test_ad)

lr.summary()
from sklearn.metrics import root_mean_squared_error as RMSE
RMSE(y_test, y_pred)

#%%
#                             OLS Regression Results                            
# ==============================================================================
# Dep. Variable:                 기온(°C)   R-squared:                       0.161
# Model:                            OLS   Adj. R-squared:                  0.157
# Method:                 Least Squares   F-statistic:                     36.30
# Date:                Wed, 28 Oct 2026   Prob (F-statistic):           3.81e-15
# Time:                        15:21:22   Log-Likelihood:                -876.73
# No. Observations:                 381   AIC:                             1759.
# Df Residuals:                     378   BIC:                             1771.
# Df Model:                           2                                         
# Covariance Type:            nonrobust                                         
# ==============================================================================
#                  coef    std err          t      P>|t|      [0.025      0.975]
# ------------------------------------------------------------------------------
# const        -19.5080     15.912     -1.226      0.221     -50.795      11.779
# 위도            -0.7885      0.096     -8.219      0.000      -0.977      -0.600
# 경도             0.5077      0.128      3.974      0.000       0.256       0.759
# ==============================================================================
# Omnibus:                      195.208   Durbin-Watson:                   1.956
# Prob(Omnibus):                  0.000   Jarque-Bera (JB):             1085.280
# Skew:                          -2.182   Prob(JB):                    2.16e-236
# Kurtosis:                      10.023   Cond. No.                     1.70e+04
# ==============================================================================



















