"""Export the selected models (train + validation refits) from the notebook checkpoints into deploy/bundle/ for the
Jetson. Run once on the PC from the repository root, in the 4010-DeepLearning env:

    python deploy/export_bundle.py
"""
import json
import os
import pickle

import numpy as np
import pandas as pd

from jetson_forecast import EWM_FEATURE_SPANS, TARGET, hourly_features

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'bundle')
RNN = 'Stacked SimpleRNN (tuned)'
REFERENCE = {'168h_to_24h': 'Greedy mean (2) (selected, refit on train + val)',
             '24h_to_1h': 'Gradient boosting + EWMA inputs (selected, refit on train + val)'}

os.makedirs(OUT, exist_ok=True)
with open('models/combined/stage1.pkl', 'rb') as f:
    stage1 = pickle.load(f)
with open('models/combined/stage2.pkl', 'rb') as f:
    stage2 = pickle.load(f)
with open('models/test_predictions_selected.pkl', 'rb') as f:
    selected = pickle.load(f)
assert selected['selected'] == {'168h_to_24h': 'Greedy mean (2)', '24h_to_1h': 'Gradient boosting + EWMA inputs'}

# Models: XGBoost as JSON (portable across xgboost versions and platforms), the RNN as numpy weights
stage1['refits']['168h_to_24h']['Gradient boosting'].save_model(os.path.join(OUT, 'xgb_168h_to_24h.json'))
stage2['ewm_models']['24h_to_1h']['Gradient boosting']['refit'].save_model(os.path.join(OUT, 'xgb_24h_to_1h_ewm.json'))
state = stage2['refits']['168h_to_24h'][RNN]['state']
np.savez(os.path.join(OUT, 'rnn_168h_to_24h.npz'), **{k: v.numpy() for k, v in state.items()})
model_cfg = stage2['networks']['168h_to_24h'][RNN]['model_cfg']

# Scaling statistics from the training rows only, exactly as the notebook computes them
features, imputed = hourly_features('household_power_consumption.txt')
n = len(features)
train_end, val_end = int(n * 0.6), int(n * 0.8)
train_rows = features.iloc[:train_end]
mu, sd = train_rows.mean(), train_rows.std(ddof=0).replace(0, 1)
gap = features[TARGET].to_numpy()
ewm_train = np.column_stack([pd.Series(gap).ewm(span=s, adjust=False).mean().to_numpy()
                             for s in EWM_FEATURE_SPANS])[:train_end]

# The notebook's stored test forecasts of the selected options, and their test MAE (measured hours)
reference = {setup: selected['rows'][setup][label][1] for setup, label in REFERENCE.items()}
np.savez(os.path.join(OUT, 'reference.npz'), **reference)
measured = ~imputed.to_numpy()
test_mae = {}
for setup, pred in reference.items():
    horizon = pred.shape[1]
    t = np.arange(n - horizon + 1 - len(pred), n - horizon + 1)  # the last len(pred) origins of the test split
    rows = t[:, None] + np.arange(horizon)
    test_mae[setup] = float(np.abs(pred - gap[rows])[measured[rows]].mean())

meta = {'columns': list(features.columns), 'mu': mu.to_dict(), 'sd': sd.to_dict(),
        'ewm_mean': ewm_train.mean(0).tolist(), 'ewm_std': ewm_train.std(0).tolist(),
        'n_rows': n, 'train_end': train_end, 'val_end': val_end,
        'rnn_depth': model_cfg['depth'], 'rnn_cfg': model_cfg, 'test_mae': test_mae}
with open(os.path.join(OUT, 'meta.json'), 'w') as f:
    json.dump(meta, f, indent=1)
print(f'Exported to {OUT}:', sorted(os.listdir(OUT)))
print('Notebook test MAE of the selected refits:', {k: round(v, 4) for k, v in test_mae.items()})
