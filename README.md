# AISE 4010 Project, Group 11: Hourly Household Electricity Load Forecasting

This project forecasts the hourly electricity use of one household. The target is `Global_active_power` in kW. Traditional baselines, an MLP, a CNN, recurrent networks, a TCN and a Transformer are compared under one controlled protocol: the same chronological split, windows, metrics and validation-only tuning. The test set is evaluated once, at the end.

All executable work, figures and tables are in **`AISE4010_Project_Group11.ipynb`**. That notebook is the single authoritative artifact.

## Problem

| | |
|---|---|
| Target | `Global_active_power` (GAP), hourly mean in kW. This equals the kWh used in that hour. |
| Setup `168h_to_24h` | The last 168 hours → the next 24 hours. This is a **day-ahead** forecast, used to plan flexible loads, battery charging or tariff choices for tomorrow. |
| Setup `24h_to_1h` | The last 24 hours → the next hour. This is a **short-term** forecast, used for real-time home energy management or demand response. |
| Inputs | Past values of every measured column plus calendar features known in advance (hour, weekday, weekend flag, yearly harmonics). No future measurements are used. |
| Metrics | MAE and RMSE in kW on measured (non-imputed) target hours, the % improvement over seasonal naive, and parameter count, training time and inference latency. |

## Dataset

**Individual Household Electric Power Consumption** (UCI Machine Learning Repository, dataset #235)

- Source: https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption
- Licence: CC BY 4.0
- One household in Sceaux, France, with 1-minute readings from December 2006 to November 2010 (about 2.07 M rows, 9 columns). The notebook resamples it to hourly.
- Split: chronological, 60 % train, 20 % validation and 20 % test, never shuffled. Scalers and imputation profiles are fitted on the training rows only.

The raw data is **not committed** because the file is about 130 MB. See [data/README.md](data/README.md) for how to get it and where to put it.

## Setup

```
conda env create -f 4010-DeepLearning.yaml
conda activate 4010-DeepLearning
```

Python 3.13, with PyTorch, scikit-learn, XGBoost, Optuna, statsmodels, pandas and matplotlib. A CUDA GPU is strongly recommended for training, but loading the checkpoints works on CPU. The exact package versions and the git commit of a run are printed in the notebook's **Reproducibility** section.

On Windows, if PyTorch cannot find the CUDA DLLs, uncomment the three `PATH` lines in the notebook's first import cell.

## Running the notebook

Open `AISE4010_Project_Group11.ipynb` with the `4010-DeepLearning` kernel. Set the flags in the **Run settings** cell, then use **Restart & Run All**.

| Flag | `True` | `False` (default) |
|---|---|---|
| `TrainStage1` | Trains the baselines, MLP and CNN (tuning and refits included) and saves them to `models/combined/stage1.pkl` | Loads that file |
| `TrainStage2` | Trains the seven recurrent/TCN models and saves them to `models/combined/stage2.pkl`. An interrupted run resumes where it stopped. | Loads that file |
| `TrainStage3` | Trains the Transformer only and saves it to `models/combined/stage3.pkl`. No other model is retrained. | Loads that file |
| `TestModels` | Scores every model on the **test set** in one pass and stores the results in `models/test_predictions*.pkl` | Plots the stored test results and runs no new test |

> **Leave `TestModels = False`.** The test set has been evaluated once and its results are stored. Setting it to `True` overwrites them.

Every loaded model is checked against the validation score saved with it, so a broken or mismatched checkpoint fails loudly.

### Run order (notebook sections)

1. Problem statement and run settings
2. Data audit: missingness, duplicates, coverage, exploratory figures and hourly resampling
3. Causal imputation and calendar features
4. Chronological split (60/20/20), training-only scaling and window shapes
5. Baselines: seasonal naive, weekly profiles, Holt-Winters, Ridge and gradient boosting
6. Stage 1: MLP and CNN, equal-footing training, Bayesian HPO and refits on train + validation
7. Stage 2: vanilla, stacked, bidirectional and dense-head LSTMs, a GRU, a SimpleRNN and a TCN
8. Stage 3: Transformer
9. Validation results for every model, plus training and HPO diagnostics
10. Further investigation (validation only): percent error, smoothed target, model cost, EWMA inputs, ensembles, and the selected model
11. Test set evaluation (one run), with error by hour and month, forecast plots, refit effect, the selected model and **Table 1** (final comparison)
12. Additional analysis: periodogram (time/frequency) and failure regime
13. Reliability and limits: empirical error bands, input-noise robustness and limitations
14. Reproducibility: environment and commit, plus a smoke test
15. Contribution log

### Expected runtime

| Run | Time |
|---|---|
| Restart & Run All, every flag `False` (load only) | about 5-10 min. Most of it is the data load and the latency timing in the cost section. |
| `TrainStage1 = True` | about 10 min on a GPU |
| `TrainStage2 = True` | about 2 h on a GPU (14 Bayesian studies of 20 trials) |
| `TrainStage3 = True` | about 40 min on a GPU |

CPU training is much slower. Inference latencies depend on the device, so only compare models timed in the same run.

## Repository layout

```
AISE4010_Project_Group11.ipynb    the project notebook (run top to bottom, outputs kept)
README.md                         this file
4010-DeepLearning.yaml            conda environment
data/README.md                    how to get the raw data (data itself not committed)
models/combined/stage1.pkl        Stage 1 models, searches and refits
models/combined/stage2.pkl        Stage 2 models, searches, refits, and the smoothed-target / EWMA-input models
models/combined/stage3.pkl        Stage 3 Transformer, its searches and refit
models/test_predictions.pkl       stored test forecasts of every model (one test run)
models/test_predictions_selected.pkl  stored test forecasts of the selected model
AISE4010_Project Information_2026.pdf  project specification
```

## Results summary

The test split (Feb to Nov 2010) was scored once, after every choice was made on validation. All numbers are in kW on measured target hours. Improvement is the drop in test MAE against seasonal naive (week). The full comparison is Table 1 in the notebook.

**Selected models.** Each one was picked as the best balance of validation error and single-window latency (Figures 20 and 21):

| Setup | Selected option | Val MAE | Test MAE | Test RMSE | vs seasonal naive | Latency |
|---|---|---|---|---|---|---|
| `168h_to_24h` | Greedy mean (2): Gradient boosting + Stacked SimpleRNN (tuned) | 0.4031 | **0.4096** | 0.5855 | **−27.4 %** | 1.97 ms |
| `24h_to_1h` | Gradient boosting + EWMA inputs | 0.3036 | **0.2947** | 0.4493 | **−47.8 %** | 0.43 ms |

Refitting on train + validation, with the same hyperparameters, lowers the test MAE further: to 0.4034 (−28.5 %) for `168h_to_24h` and 0.2832 (−49.8 %) for `24h_to_1h`.

**Best model of each stage.** "Best" means best on validation; the table gives that model's test MAE:

| Setup | Seasonal naive | Best baseline (gradient boosting) | Stage 1 | Stage 2 | Stage 3 (Transformer, tuned) |
|---|---|---|---|---|---|
| `168h_to_24h` | 0.5643 | 0.4134 | CNN (tuned) 0.4231 | TCN (tuned) 0.4236 | 0.4274 |
| `24h_to_1h` | 0.5644 | 0.2943 | MLP (tuned) 0.3156 | Vanilla LSTM (tuned) 0.2985 | 0.3089 |

**Takeaways**
- Gradient boosting on the same windows is the strongest single model in both setups. No single neural network beats it on validation or test.
- The deep models are within about 1-5 % of gradient boosting. Their errors differ from its errors, which is why the 2-model ensemble is the most accurate option for the day-ahead setup.
- The Transformer is competitive but not the best: it ranks 8th of 24 models on validation for `168h_to_24h` and 10th of 24 for `24h_to_1h`. It also needs the longest tuning time.
- Validation and test MAE agree closely, within about 0.01 kW for the selected options, so the validation-only selection held up on unseen data.
- The 80 % empirical error bands, built from validation residuals, cover 79.9 % (`168h_to_24h`) and 80.5 % (`24h_to_1h`) of measured test hours.
- **Failure regime** (Figure 37): the error grows with the load. In the top load quintile the forecasts are too low on average (bias −0.70 kW day-ahead, −0.42 kW hour-ahead). In the lowest quintile they are slightly too high. Most of the worst test days fall on weekends: every one of the five worst for `24h_to_1h`, and three of five for `168h_to_24h`.

