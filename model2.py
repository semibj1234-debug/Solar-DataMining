#%% 0. Config & imports
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pyproj import Transformer
from sklearn.linear_model import LinearRegression, TweedieRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
from lightgbm import LGBMRegressor

DATA_DIR = Path(r'C:/Users/user/내 드라이브/01_KIT/01_3학년 2학기/데이터마이닝/Term Project')
SEED = 42
RUN_TEST = False  # 모든 개선 및 모델 선정 완료 후 True
SPATIAL_VAL_STRIDE = 1  # 시험 실행 시만 증가; 모든 모델에 동일 적용
BASE = ['OLS', '1NN', 'DCT', 'SLP']
ADV = ['GLM', 'SVR', 'LGBM', 'MLP']
MODELS = BASE + ADV
NONNEG = {'일사(MJ/m2)', '강수량(mm)', '풍속(m/s)'}
WIND = '풍향(16방위)'
TIME_COLS = ['hour_sin', 'hour_cos', 'doy_sin', 'doy_cos']
CAP = '설비용량(kW)'
plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False

#%% 1. Shared model functions
def get_model(name, step, col=None):
    if name == 'OLS':
        return LinearRegression()
    if name == '1NN':
        return KNeighborsRegressor(n_neighbors=1)
    if name == 'DCT':
        return DecisionTreeRegressor(random_state=SEED)
    if name == 'SLP':
        return MLPRegressor(hidden_layer_sizes=(), activation='identity',
                            solver='lbfgs', alpha=0, max_iter=500, random_state=SEED)
    if name == 'GLM':
        if step == 2 or col in NONNEG:
            return TweedieRegressor(power=1.5, link='log', alpha=0, max_iter=1000)
        return LinearRegression()
    if name == 'SVR':
        return SVR(kernel='rbf', C=1.0, epsilon=0.1, gamma='scale')
    if name == 'LGBM':
        return LGBMRegressor(n_estimators=100, learning_rate=.05,
                             num_leaves=7 if step == 1 else 31,
                             min_child_samples=5 if step == 1 else 20,
                             random_state=SEED, verbosity=-1,
                             n_jobs=1 if step == 1 else -1)
    if name == 'MLP':
        return MLPRegressor(hidden_layer_sizes=(32, 16), activation='relu',
                            solver='lbfgs' if step == 1 else 'adam',
                            alpha=.0001, max_iter=500, random_state=SEED)
    raise ValueError(name)


def fit_predict(X, y, X_pred, name, step, col=None):
    y = np.asarray(y, dtype=float)
    if not np.isfinite(y).all():
        raise ValueError('Nonfinite response')
    if np.ptp(y) == 0:
        return np.full(len(X_pred), y[0])
    model = get_model(name, step, col)
    if isinstance(model, TweedieRegressor) and (y < 0).any():
        raise ValueError(f'{col}: negative response for Tweedie')
    if name in ['SLP', 'SVR', 'MLP']:
        mean, std = y.mean(), max(y.std(), 1e-12)
        model.fit(X, (y - mean) / std)
        pred = model.predict(X_pred) * std + mean
    else:
        model.fit(X, y)
        pred = model.predict(X_pred)
    if step == 2 or col in NONNEG:
        pred = np.maximum(pred, 0)
    return pred


def coordinate_scale(train, *others):
    center = train.mean(axis=0)
    scale = np.sqrt(np.var(train, axis=0).mean())
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('Invalid spatial coordinate scale')
    return tuple((x - center) / scale for x in (train, *others))


def spatial(X, Y, X_pred, name, col):
    out = np.full((len(Y), len(X_pred)), np.nan)
    for i, y in enumerate(Y):
        valid = np.isfinite(y)
        if valid.sum() < 3:  # common support for all eight models
            continue
        out[i] = fit_predict(X[valid], y[valid], X_pred, name, 1, col)
    return out


def evaluate(y, pred, capacity=None):
    out = {'MAE': mean_absolute_error(y, pred),
           'RMSE': np.sqrt(mean_squared_error(y, pred))}
    if capacity is not None:
        capacity = np.asarray(capacity)
        if not np.isfinite(capacity).all() or (capacity <= 0).any():
            raise ValueError('Invalid capacity')
        out['NMAE(%)'] = np.mean(np.abs(y - pred) / capacity) * 100
    return out


#%% 2. Load & preprocessing
def load_data(data_dir):
    weather_files = [
        'weather_220401_230331.csv', 'weather_20230401_20240331.csv',
        'weather_20240401_20250331.csv', 'weather_20250401_20260331.csv',
        'weather_20260401_20260630.csv', 'weather_20230331.csv',
        'weather_20240331.csv', 'weather_20250331.csv', 'weather_20260331.csv',
        'weather_20260630.csv', 'weather_20260301_20260331.csv']
    w = pd.concat([pd.read_csv(data_dir / f, encoding='cp949', low_memory=False)
                   for f in weather_files], ignore_index=True)
    t = pd.read_csv(data_dir / 'target_한국동서발전(주)_태양광 발전량 데이터.csv', encoding='cp949')
    m = pd.read_csv(data_dir / 'META_기상관측.csv', encoding='cp949')
    return w, t, m


def preprocess_weather(w):
    w = w.copy()
    w['일시'] = pd.to_datetime(w['일시'], errors='raise')
    print('Duplicate weather keys:', w.duplicated(['지점', '일시']).sum())
    w = w.drop_duplicates(['지점', '일시']).sort_values(['지점', '일시']).reset_index(drop=True)
    cols = w.columns
    qc_dict = {cols[i-1]: c for i, c in enumerate(cols) if 'QC플래그' in c and i > 0}
    if not qc_dict:
        raise ValueError('QC columns missing')
    period = np.select([w['일시'].dt.year <= 2024, w['일시'].dt.year == 2025],
                       ['train', 'val'], default='test')
    w['period'] = period
    keys = ['지점', '일시']
    clean = w[keys].copy()
    observed = w[keys].copy()
    for col, qc_col in qc_dict.items():
        raw = pd.to_numeric(w[col], errors='raise')
        qc = pd.to_numeric(w[qc_col], errors='raise')
        normal = raw.notna() & ~qc.isin([1, 9])
        bad_obs = raw.notna() & qc.isin([1, 9])
        keep_nan = raw.isna() & ~qc.isin([0, 1])
        # Wind direction: exclude calm (0) and encode compass degrees.
        # Verify actual provider convention before use.
        is_wind = '풍향' in col
        if is_wind:
            if ((raw.dropna() < 0) | (raw.dropna() > 360)).any():
                raise ValueError('Wind direction outside 0..360; verify units')
            normal = normal & raw.ne(0)
            keep_nan = keep_nan | raw.eq(0)
            rad = np.deg2rad(raw.mask(raw.eq(0)))
            series = {col + '_sin': np.sin(rad), col + '_cos': np.cos(rad)}
        else:
            series = {col: raw}
        for name, values in series.items():
            values = values.mask(bad_obs)
            if col in NONNEG:
                if (values.dropna() < 0).any():
                    raise ValueError(f'{col}: negative valid observation; check QC')
            if col == '강수량(mm)':
                # Preserves prior assumption: missing with no QC means no rain.
                values = values.mask(raw.isna() & qc.isna(), 0)
            else:
                tmp = w[['지점', 'period', '일시']].copy()
                tmp['value'] = values
                # actual elapsed time, not row position; no split-boundary crossing
                for _, group in tmp.groupby(['지점', 'period'], sort=False):
                    v = pd.Series(group['value'].to_numpy(), index=group['일시'])
                    values.loc[group.index] = v.interpolate(method='time', limit_area='inside').to_numpy()
                values = values.mask(keep_nan)
            clean[name] = values
            observed[name] = normal
    return clean, observed, list(clean.columns.difference(keys, sort=False))


def preprocess_target(t):
    t = t.copy()
    t[CAP] = pd.to_numeric(t.pop('설비용량(MW)'), errors='raise') * 1000
    # Original EDA indicated swapped labels. Fail if not consistent with Korea.
    t[['위도', '경도']] = t[['경도', '위도']].to_numpy()
    ids = ['날짜', '경도', '위도', '발전기명', CAP]
    hours = [f'{h:02d}시' for h in range(1,25)]
    t = t.melt(id_vars=ids, value_vars=hours, var_name='시간', value_name='발전량')
    t['일시'] = pd.to_datetime(t['날짜']) + pd.to_timedelta(t['시간'].str[:-1].astype(int), unit='h')
    t['발전량'] = pd.to_numeric(t['발전량'], errors='raise')
    if t.duplicated(['발전기명', '일시']).any():
        raise ValueError('Duplicate generator/time keys')
    if not np.isfinite(t[CAP]).all() or (t[CAP] <= 0).any():
        raise ValueError('Invalid capacity')
    if (t['발전량'].dropna() < 0).any():
        raise ValueError('Negative generation; verify data')
    return t.drop(columns=['날짜', '시간']).sort_values(['발전기명','일시']).reset_index(drop=True)


def add_coordinates(df):
    df = df.copy()
    for c in ['위도', '경도']:
        df[c] = pd.to_numeric(df[c], errors='raise')
    if not (df['위도'].between(30, 45) & df['경도'].between(120, 135)).all():
        raise ValueError('Missing or invalid Korea coordinates; verify metadata/axis swap')
    transformer = Transformer.from_crs(4326, 5179, always_xy=True)
    df['x'], df['y'] = transformer.transform(df['경도'].to_numpy(), df['위도'].to_numpy())
    return df


#%% 3. Spatial validation and inference
def spatial_validation(weather, observed, weather_cols, station_meta, train_stns, val_stns):
    X_sp_train, X_sp_val = coordinate_scale(
        station_meta.loc[train_stns, ['x','y']].to_numpy(),
        station_meta.loc[val_stns, ['x','y']].to_numpy())
    w = weather[weather['일시'].dt.year <= 2024]
    scores = []
    for col in weather_cols:
        piv = w.pivot(index='일시', columns='지점', values=col).iloc[::SPATIAL_VAL_STRIDE]
        Y_train = piv.reindex(columns=train_stns).to_numpy()
        Y_val = piv.reindex(columns=val_stns).to_numpy()
        obs = observed.pivot(index='일시', columns='지점', values=col)
        mask = obs.reindex(index=piv.index, columns=val_stns).fillna(False).to_numpy(dtype=bool)
        mask &= np.isfinite(Y_val)
        # Do not fit on dates with no valid validation labels
        dates = mask.any(axis=1) & (np.isfinite(Y_train).sum(axis=1) >= 3)
        Y_train, Y_val, mask = Y_train[dates], Y_val[dates], mask[dates]
        if not mask.any():
            print('No spatial validation support:', col)
            continue
        preds = {}
        for name in MODELS:
            preds[name] = spatial(X_sp_train, Y_train, X_sp_val, name, col)
            print('Spatial:', col, name, flush=True)
        common = mask.copy()
        for pred in preds.values():
            common &= np.isfinite(pred)
        if not common.any():
            raise ValueError(f'{col}: no common evaluation samples')
        for name, pred in preds.items():
            scores.append({'변수': col, '모델': name,
                           'Group': 'Baseline' if name in BASE else 'Advanced',
                           'N': int(common.sum()), 'Coverage': common.sum()/mask.sum(),
                           **evaluate(Y_val[common], pred[common])})
    if not scores:
        raise ValueError('No spatial scores')
    return pd.DataFrame(scores)


def spatial_inference(weather, target, station_meta, best):
    # Refit using all available stations; scaling also fitted on all 97 stations.
    plants = target[['x','y']].drop_duplicates().reset_index(drop=True)
    ids = station_meta.index
    X_sp_all, X_sp_plant = coordinate_scale(
        station_meta[['x','y']].to_numpy(), plants[['x','y']].to_numpy())
    out = target.copy()
    for col, name in best.items():
        piv = weather.pivot(index='일시', columns='지점', values=col)
        piv = piv.loc[piv.index.isin(out['일시'])]
        Y_all = piv.reindex(columns=ids).to_numpy()
        pred = spatial(X_sp_all, Y_all, X_sp_plant, name, col)
        for i, row in plants.iterrows():
            mask = out['x'].eq(row['x']) & out['y'].eq(row['y'])
            out.loc[mask, col] = out.loc[mask, '일시'].map(pd.Series(pred[:,i], index=piv.index))
    return out


#%% 4. Temporal preprocessing & comparison
def temporal_features(data, weather_cols):
    df = data.dropna(subset=['발전량']).copy()
    h = df['일시'].dt.hour
    doy = df['일시'].dt.dayofyear - 1
    days = np.where(df['일시'].dt.is_leap_year, 366, 365)
    df['hour_sin'], df['hour_cos'] = np.sin(2*np.pi*h/24), np.cos(2*np.pi*h/24)
    df['doy_sin'], df['doy_cos'] = np.sin(2*np.pi*doy/days), np.cos(2*np.pi*doy/days)
    train = df[df['일시'].dt.year <= 2024].copy()
    val = df[df['일시'].dt.year == 2025].copy()
    test = df[df['일시'].dt.year == 2026].copy()
    if train.empty or val.empty or test.empty:
        raise ValueError('Empty temporal split; verify dates')
    features = [c for c in weather_cols + TIME_COLS + [CAP] if train[c].notna().any()]
    # Do not treat dates with no station data as ordinary missing covariates.
    weather_features = [c for c in weather_cols if c in features]
    if not weather_features:
        raise ValueError('No usable interpolated weather features')
    for label, part in [('train',train),('val',val),('test',test)]:
        n = part[weather_features].notna().any(axis=1).sum()
        print(label, 'rows with weather:', n, '/', len(part))
    train, val, test = [p.loc[p[weather_features].notna().any(axis=1)].copy() for p in (train,val,test)]
    if any(p.empty for p in (train,val,test)):
        raise ValueError('No weather overlap in a temporal split')
    categories = sorted(train['발전기명'].unique())
    def design(part):
        if not part['발전기명'].isin(categories).all():
            raise ValueError('Unseen generator in validation/test')
        x = part[features].copy()
        # full one-hot retained for equal nominal distances in 1NN;
        # OLS prediction works via least squares; coefficients not uniquely identified.
        for i, cat in enumerate(categories):
            x[f'generator_{i}'] = part['발전기명'].eq(cat).astype(float)
        return x
    X_tm_train, X_tm_val, X_tm_test = map(design, (train,val,test))
    median = X_tm_train.median()
    scale_cols = [c for c in features if c not in TIME_COLS and not ('풍향' in c and c.endswith(('_sin','_cos')))]
    scaler = StandardScaler()
    for i, x in enumerate((X_tm_train,X_tm_val,X_tm_test)):
        x.fillna(median, inplace=True)
        if scale_cols:
            x[scale_cols] = scaler.fit_transform(x[scale_cols]) if i == 0 else scaler.transform(x[scale_cols])
        if not np.isfinite(x.to_numpy()).all():
            raise ValueError('Nonfinite temporal features')
    return (train,val,test), (X_tm_train,X_tm_val,X_tm_test)


def temporal_validation(parts, matrices, names):
    train,val,_ = parts
    X_tm_train,X_tm_val,_ = matrices
    scores, predictions = [], {}
    for name in names:
        pred = fit_predict(X_tm_train, train['발전량'], X_tm_val, name, 2)
        predictions[name] = pred
        scores.append({'모델': name, 'Group': 'Baseline' if name in BASE else 'Advanced',
                       **evaluate(val['발전량'].to_numpy(), pred, val[CAP])})
        print('Temporal:', name, flush=True)
    return pd.DataFrame(scores).sort_values('NMAE(%)'), predictions


#%% 5. Run experiment
def main():
    w,t,m = load_data(DATA_DIR)
    weather, observed, weather_cols = preprocess_weather(w)
    del w
    target = add_coordinates(preprocess_target(t))
    # Do not silently discard conflicting coordinate histories.
    m = m[['지점','경도','위도']].drop_duplicates()
    if m['지점'].duplicated().any():
        raise ValueError('Station relocation/conflicting metadata: resolve by observation date')
    meta = add_coordinates(m)
    weather = weather.merge(meta[['지점','x','y']], on='지점', how='left', validate='many_to_one')
    if not np.isfinite(weather[['x','y']]).all().all():
        raise ValueError('Missing station coordinates')
    station_meta = weather[['지점','x','y']].drop_duplicates('지점').set_index('지점').sort_index()
    if len(station_meta) != 97:
        raise ValueError(f'Expected 97 stations, found {len(station_meta)}')
    ids = np.random.default_rng(SEED).permutation(station_meta.index.to_numpy())
    train_stns, val_stns = np.sort(ids[:70]), np.sort(ids[70:])
    spatial_scores = spatial_validation(weather, observed, weather_cols, station_meta, train_stns, val_stns)
    spatial_scores.to_csv(DATA_DIR/'spatial_scores.csv', index=False, encoding='utf-8-sig')
    best_base = spatial_scores[spatial_scores['모델'].isin(BASE)].sort_values('MAE').drop_duplicates('변수').set_index('변수')['모델']
    best_all = spatial_scores.sort_values('MAE').drop_duplicates('변수').set_index('변수')['모델']
    # Two input datasets isolate spatial improvement from temporal model improvement.
    spatial_base = spatial_inference(weather, target, station_meta, best_base)
    spatial_all = spatial_inference(weather, target, station_meta, best_all)
    spatial_base.to_csv(DATA_DIR/'step1_baseline_prediction.csv', index=False, encoding='utf-8-sig')
    spatial_all.to_csv(DATA_DIR/'step1_advanced_prediction.csv', index=False, encoding='utf-8-sig')
    # Match exact temporal rows across the two input datasets.
    common_cols = list(best_base.index.intersection(best_all.index))
    common = (spatial_base[common_cols].notna().any(axis=1) &
              spatial_all[common_cols].notna().any(axis=1))
    base_parts, base_matrices = temporal_features(spatial_base.loc[common], common_cols)
    all_parts, all_matrices = temporal_features(spatial_all.loc[common], common_cols)
    base_scores, _ = temporal_validation(base_parts, base_matrices, BASE)
    all_scores, preds = temporal_validation(all_parts, all_matrices, MODELS)
    comparison = pd.concat([base_scores.assign(Input='Baseline spatial'),
                            all_scores.assign(Input='Selected spatial')], ignore_index=True)
    comparison.to_csv(DATA_DIR/'temporal_scores.csv', index=False, encoding='utf-8-sig')
    print(comparison.to_string(index=False))
    mae = spatial_scores.pivot(index='변수',columns='모델',values='MAE').reindex(columns=MODELS)
    plt.figure(figsize=(12,8))
    sns.heatmap(mae.div(mae.min(axis=1).replace(0,np.nan),axis=0),annot=True,fmt='.2f',cmap='Blues_r')
    plt.tight_layout()
    plt.show()
    # Choose between both pipelines using validation only.
    winner = comparison.sort_values('NMAE(%)').iloc[0]
    if winner['Input'] == 'Baseline spatial':
        parts, matrices = base_parts, base_matrices
    else:
        parts, matrices = all_parts, all_matrices
    name = winner['모델']
    train,val,test = parts
    X_tm_train,X_tm_val,X_tm_test = matrices
    val_pred = fit_predict(X_tm_train,train['발전량'],X_tm_val,name,2)
    residual = val.assign(잔차=val['발전량'].to_numpy()-val_pred,
                          hour=val['일시'].dt.hour,month=val['일시'].dt.month)
    fig, axes = plt.subplots(1,2,figsize=(12,4))
    sns.boxplot(data=residual,x='hour',y='잔차',ax=axes[0])
    sns.boxplot(data=residual,x='month',y='잔차',ax=axes[1])
    plt.tight_layout()
    plt.show()
    print('Selected on validation:', winner.to_dict())
    if RUN_TEST:
        pred = fit_predict(X_tm_train,train['발전량'],X_tm_test,name,2)
        print('Test:',evaluate(test['발전량'].to_numpy(),pred,test[CAP]))
        test.assign(예측발전량=pred,잔차=test['발전량'].to_numpy()-pred).to_csv(
            DATA_DIR/'step2_test_prediction.csv',index=False,encoding='utf-8-sig')

if __name__ == '__main__':
    main()
