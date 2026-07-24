# thermal-treatment

A PyTorch neural-network regressor that predicts the **CIELAB colour change (ΔE)** of thermally-treated wood from its treatment temperature, treatment time, and pre-treatment surface colour, plus the statistical analysis scripts used to prepare and study the data.

## Overview

Wood samples of three species — **Ash**, **Oak**, and **Yellow Poplar** — were heat-treated at several temperature/time combinations, and their surface colour was measured in the CIELAB `L* a* b*` space before and after treatment. This repo cleans the raw colorimetry measurements, computes the colour difference `ΔE = sqrt(ΔL*² + Δa*² + Δb*²)` (CIE76) as the regression target, and trains a small fully-connected network (`5 → 12 → 1`) to predict ΔE from five inputs: temperature, time, and the before-treatment `L*`, `a*`, `b*`. It also includes per-condition mean/variance summaries, an ANOVA/Tukey-HSD analysis of colour change versus temperature, and plotting utilities for regression and time-sweep predictions.

## Requirements

There is no `requirements.txt` or `environment.yml` in the repo. Based on the imports, you need Python 3 and:

- `torch` (PyTorch)
- `numpy`
- `pandas`
- `matplotlib`
- `scikit-learn`
- `scipy`
- `statsmodels`
- `joblib`
- `openpyxl` (so `pandas` can read the `.xlsx` source files)

Install, for example:

```bash
pip install torch numpy pandas matplotlib scikit-learn scipy statsmodels joblib openpyxl
```

## Data layout

Raw and processed data live under `Data4Dipesh/<Species>/`, where `<Species>` is one of `Ash`, `Oak`, `YellowPoplar`:

- `<Species>_Front.xlsx` / `<Species>_Back.xlsx` — raw measurements, one worksheet per `temperature-time` condition (e.g. `225-10`), with columns `Temperature/℃`, `Time/s`, `Point_No`, and `L*/a*/b*` Before and After.
- `<Species>_Front_Clean.csv` — cleaned data produced by `clean_data.py` (consumed by training/inference).
- `<Species>_Front_mean_var.csv` — per-condition mean/std summary produced by `data_mean_var.py`.

The scripts sweep temperatures `225, 250, 275, 300, 325` and times `10, 20, 30, 40, 50`, keeping measurement points `5–20` and dropping colour-difference outliers beyond ±2σ.

> **Note:** each script hard-codes the species via an `exp_name` variable near the top (e.g. `exp_name = "YellowPoplar"`). Edit it to switch species before running.

## Usage

### 1. Clean the raw data

Reads `<Species>_Front.xlsx`, filters points/outliers, and writes `<Species>_Front_Clean.csv`.

```bash
python clean_data.py
```

### 2. (Optional) Summaries and statistics

```bash
python data_mean_var.py   # writes <Species>_Front_mean_var.csv (per-condition Lab deltas + ΔE mean/std)
python duncan_anova.py    # one-way ANOVA + Tukey HSD of ΔE vs temperature; saves temp_vs_time_vs_color_diff.png
```

`duncan_anova.py` ends in a `pdb.set_trace()` breakpoint, so it drops into the debugger after printing/saving its results.

### 3. Train the model

Loads the cleaned CSV, applies an 80/20 train/test split with `MinMaxScaler` normalisation (`get_train_test.py`), trains the `ANN_model` (`network.py`) for 300 epochs with Adam and MSE loss, and saves weights to `<Species>_model.pt`.

```bash
python train.py
```

To change the network width or I/O size, edit `network.py`:

```python
self.linear1 = torch.nn.Linear(5, 12)  # 5 = inputs (temp, time, L*, a*, b* before); 12 = hidden units
self.linear2 = torch.nn.Linear(12, 1)  # 1 = output (predicted ΔE)
```

### 4. Regression plots

Loads `<Species>_model.pt` and plots predictions vs. ground truth for the chosen split, saving `<Species>_<split>_regression.png`. Set `exp_name` and `data_split` (`"train"` or `"test"`) at the top of the file.

```bash
python inference.py
```

### 5. Time-sweep inference

For a fixed temperature and before-treatment colour, predicts ΔE across a range of times and saves `<Species>_E_orig_predict_E.png`. It loads the pre-fitted scalers `scaler_train.save` / `scaler_test.save` (committed in the repo) via `joblib`.

```bash
python inference_time.py
```

> **Note:** `inference_time.py` sets `exp_name = "yellowpoplar"` (lower-case) and then loads `"{exp_name}_model.pt"`, but the saved weights use capitalised names (`YellowPoplar_model.pt`). Adjust `exp_name` to match an existing `.pt` file before running.

## Results / Figures

Pre-generated figures committed in the repo:

**Test-set regression (prediction vs. ground-truth ΔE):**

| Ash | Oak | Yellow Poplar |
|-----|-----|---------------|
| ![Ash test regression](Ash_test_regression.png) | ![Oak test regression](Oak_test_regression.png) | ![Yellow Poplar test regression](YellowPoplar_test_regression.png) |

**Colour change vs. temperature and time (from `duncan_anova.py`):**

![Temperature vs time vs colour difference](temp_vs_time_vs_color_diff.png)

**Predicted ΔE across a time sweep (from `inference_time.py`):**

![Oak time-sweep prediction](oak_E_orig_predict_E.png)

**Training-metric curves (MSE / RMSE / MAPE / R²):**

![Training loss curves](loss_func.png)

Each regression plot title reports the R² for that split. Additional saved figures include `Ash_train_regression.png`, `Oak_train_regression.png`, `YellowPoplar_train_regression.png`, `ash_E_orig_predict_E.png`, and `yellowpoplar_E_orig_predict_E.png`.

## Datasets

The colorimetry data is bundled in the repo under `Data4Dipesh/` (Ash, Oak, and Yellow Poplar before/after thermal-treatment `L* a* b*` measurements). It is project-provided data and is not sourced from a public dataset.

## License

Released under the MIT License. See [LICENSE](LICENSE).
