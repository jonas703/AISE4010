"""Run the selected forecasting models (Combined_Stage1_Stage2.ipynb, SELECTED, train + validation refits) on the test
split and check them against the notebook's stored test forecasts. Needs only numpy, pandas and xgboost.

    python3 jetson_forecast.py --data household_power_consumption.txt --bundle bundle

* 168h_to_24h: mean of XGBoost and Stacked SimpleRNN (tuned)   -> next 24 h from the last 168 h
* 24h_to_1h:   XGBoost with EWMA-of-GAP inputs                 -> next hour from the last 24 h
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import xgboost as xgb

TARGET = 'Global_active_power'
DAY, WEEK = 24, 168
EWM_FEATURE_SPANS = (24, 168, 720)
SETUPS = {'168h_to_24h': {'lookback': 168, 'horizon': 24}, '24h_to_1h': {'lookback': 24, 'horizon': 1}}


def hourly_features(path):
    """Notebook cells 3-15: hourly means (+ within-hour GAP std / max), causal imputation, calendar features.
    Returns (features, imputed) with the notebook's column order."""
    df = pd.read_csv(path, sep=';', na_values='?', low_memory=False)
    df.index = pd.to_datetime(df['Date'] + ' ' + df['Time'], format='%d/%m/%Y %H:%M:%S')
    df = df.drop(columns=['Date', 'Time', 'Global_intensity']).astype(float)

    hourly_raw = df.resample('h').mean()
    hourly_raw[['GAP_std_1h', 'GAP_max_1h']] = df[TARGET].resample('h').agg(['std', 'max']).to_numpy()
    hourly_raw.loc[df[TARGET].resample('h').count() < 30] = np.nan
    imputed = hourly_raw[TARGET].isna()

    run_len = imputed.groupby((imputed != imputed.shift()).cumsum()).transform('size')
    short_gap = imputed & (run_len <= 3)
    hourly = hourly_raw.copy()
    hourly.loc[short_gap] = hourly_raw.ffill().loc[short_gap]
    for _ in range(2):
        hourly = hourly.fillna(hourly.shift(WEEK))
    hourly = hourly.ffill().dropna()
    imputed = imputed.loc[hourly.index]

    features, idx = hourly.copy(), hourly.index
    dow = idx.day_of_week.to_numpy()
    year_phase = 2 * np.pi * ((idx.day_of_year.to_numpy() - 1) + idx.hour.to_numpy() / 24) / 365.2425
    features['hour_sin'] = np.sin(2 * np.pi * idx.hour / 24)
    features['hour_cos'] = np.cos(2 * np.pi * idx.hour / 24)
    features['dow_sin'] = np.sin(2 * np.pi * dow / 7)
    features['dow_cos'] = np.cos(2 * np.pi * dow / 7)
    features['is_weekend'] = (dow >= 5).astype(float)
    for harmonic in (1, 2):
        features[f'year_sin_{harmonic}'] = np.sin(harmonic * year_phase)
        features[f'year_cos_{harmonic}'] = np.cos(harmonic * year_phase)
    return features, imputed


def model_inputs(features, meta):
    """Scaled inputs (notebook X_all), the same plus the scaled EWMA columns (X_ewm), and GAP in kW."""
    assert list(features.columns) == meta['columns'], 'feature columns differ from the exported model'
    X_all = ((features - pd.Series(meta['mu'])) / pd.Series(meta['sd']))[meta['columns']].to_numpy(np.float32)
    gap = features[TARGET].to_numpy()
    ewm_raw = np.column_stack([pd.Series(gap).ewm(span=s, adjust=False).mean().to_numpy() for s in EWM_FEATURE_SPANS])
    ewm_scaled = (ewm_raw - np.array(meta['ewm_mean'])) / np.array(meta['ewm_std'])
    return X_all, np.hstack([X_all, ewm_scaled]).astype(np.float32), gap


def window_origins(a, b, lookback, horizon):
    """Notebook make_windows: origins t whose targets t..t+horizon-1 lie in [a, b); inputs are rows t-lookback..t-1."""
    return np.arange(max(a, lookback, WEEK), b - horizon + 1)


def windows(X, t, lookback):
    return np.stack([X[i - lookback:i] for i in t])


def gb_features(X, horizon, target_idx):
    """Notebook gb_features: a compact summary of a 168 h window, or the whole (small) 24 h window."""
    y = X[:, :, target_idx]
    if X.shape[1] >= WEEK:
        return np.hstack([y[:, -DAY:], y[:, :horizon], y[:, -DAY:].mean(1, keepdims=True),
                          y.mean(1, keepdims=True), X[:, -1]])
    return X.reshape(len(X), -1)


def simple_rnn(X, weights, depth):
    """Notebook Recurrent(cell='RNN') in eval mode: stacked tanh RNN layers, last hour -> linear head.
    ponytail: numpy instead of torch/ONNX/TensorRT, the net is ~10k params; switch if a bigger network is deployed."""
    h_seq = X
    for layer in range(depth):
        w_ih, w_hh = weights[f'layers.{layer}.weight_ih_l0'], weights[f'layers.{layer}.weight_hh_l0']
        bias = weights[f'layers.{layer}.bias_ih_l0'] + weights[f'layers.{layer}.bias_hh_l0']
        x_proj = h_seq @ w_ih.T + bias  # input part for every hour at once
        h, out = np.zeros((len(X), w_hh.shape[0]), np.float32), []
        for step in range(X.shape[1]):
            h = np.tanh(x_proj[:, step] + h @ w_hh.T)
            out.append(h)
        h_seq = np.stack(out, axis=1)
    return h_seq[:, -1] @ weights['head.weight'].T + weights['head.bias']


class Forecaster:
    """The two selected options, loaded from the exported bundle. Every forecast is in kW."""

    def __init__(self, bundle):
        with open(os.path.join(bundle, 'meta.json')) as f:
            self.meta = json.load(f)
        self.target_idx = self.meta['columns'].index(TARGET)
        self.xgb_day = xgb.Booster(model_file=os.path.join(bundle, 'xgb_168h_to_24h.json'))
        self.xgb_hour = xgb.Booster(model_file=os.path.join(bundle, 'xgb_24h_to_1h_ewm.json'))
        for booster in (self.xgb_day, self.xgb_hour):
            # one window is too small to split across threads, and idle OpenMP threads slow the numpy RNN that follows
            booster.set_param({'nthread': 1})
        self.rnn = dict(np.load(os.path.join(bundle, 'rnn_168h_to_24h.npz')))

    def to_kw(self, y):
        return y * self.meta['sd'][TARGET] + self.meta['mu'][TARGET]

    def day_ahead(self, X):
        """168h_to_24h: X (n, 168, 17) scaled inputs -> (n, 24) kW, mean of XGBoost and the SimpleRNN."""
        gb = self.xgb_day.inplace_predict(gb_features(X, 24, self.target_idx)).reshape(len(X), 24)
        rnn = simple_rnn(X, self.rnn, self.meta['rnn_depth'])
        return (self.to_kw(gb) + self.to_kw(rnn)) / 2

    def hour_ahead(self, X_ewm):
        """24h_to_1h: X_ewm (n, 24, 20) scaled inputs with EWMA columns -> (n, 1) kW."""
        return self.to_kw(self.xgb_hour.inplace_predict(gb_features(X_ewm, 1, self.target_idx)).reshape(len(X_ewm), 1))


def single_window_ms(fn, X, calls=200):
    """Median latency of one-window calls, after a warm-up call (as in the notebook's cost section)."""
    fn(X[:1])
    times = []
    for i in range(calls):
        start = time.perf_counter()
        fn(X[i:i + 1])
        times.append((time.perf_counter() - start) * 1e3)
    return float(np.median(times))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data', default='household_power_consumption.txt', help='raw UCI file (; separated)')
    parser.add_argument('--bundle', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'bundle'))
    parser.add_argument('--tol', type=float, default=1e-3, help='max allowed |forecast - notebook forecast| in kW')
    args = parser.parse_args()

    model = Forecaster(args.bundle)
    meta = model.meta
    start = time.perf_counter()
    features, imputed = hourly_features(args.data)
    X_all, X_ewm, gap = model_inputs(features, meta)
    print(f'Preprocessed {len(features)} hourly rows in {time.perf_counter() - start:.1f} s')
    assert len(features) == meta['n_rows'], f"{len(features)} hourly rows, the notebook had {meta['n_rows']}"

    reference = np.load(os.path.join(args.bundle, 'reference.npz'))
    measured = ~imputed.to_numpy()
    runs = {'168h_to_24h': (X_all, model.day_ahead), '24h_to_1h': (X_ewm, model.hour_ahead)}
    ok = True
    for setup, (inputs, fn) in runs.items():
        w = SETUPS[setup]
        t = window_origins(meta['val_end'], len(features), w['lookback'], w['horizon'])
        rows = t[:, None] + np.arange(w['horizon'])
        X = windows(inputs, t, w['lookback'])

        start = time.perf_counter()
        pred = fn(X)
        batch_s = time.perf_counter() - start
        diff = np.abs(pred - reference[setup]).max()
        mae = np.abs(pred - gap[rows])[measured[rows]].mean()
        ok &= diff <= args.tol
        print(f'{setup}: {len(t)} test windows | test MAE {mae:.4f} kW (notebook {meta["test_mae"][setup]:.4f}) | '
              f'max |diff| vs notebook {diff:.2e} kW [{"OK" if diff <= args.tol else "FAIL"}] | '
              f'all windows {batch_s:.2f} s | single window {single_window_ms(fn, X):.2f} ms (median)')
    print('VERIFY PASSED' if ok else 'VERIFY FAILED')
    raise SystemExit(0 if ok else 1)


if __name__ == '__main__':
    main()
