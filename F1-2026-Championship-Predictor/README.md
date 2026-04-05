# 🏎️ F1 2026 Constructors’ Championship Predictor

## 📌 Project overview

This project uses **machine learning (XGBoost)** to predict **2026 Formula 1 Constructors’ Championship** outcomes. The **2026 technical regulations** bring a **50/50 power split (ICE/ERS)**, **active aerodynamics**, and **significant weight** changes; this repo simulates many technical scenarios to see which **team architectures** look most robust under those rules.

The model predicts **`Simulated_Championship_Points`** from a **synthetic dataset** built from **FIA-style constraints** and **2024–2025 performance baselines** (standings, PU suppliers, ATR-style tunnel limits).

## 🛠️ Technical architecture

The pipeline follows a standard data-science flow:

**Synthetic data generation → feature engineering → hyperparameter search → evaluation.**

### 1. Data engineering

The dataset has **500 scenarios** (10 teams × 50 simulated seasons) covering ideas such as:

- **PU reliability index** — stronger penalty for **new manufacturers** (e.g. Audi, Red Bull–Ford).
- **MGU-K efficiency** — reflects the **350 kW** recovery context in the narrative.
- **Active aero adaptation** — score for **X- / Z-mode** style exploitation.
- **ATR (aero testing restrictions)** — **inverse** link between **2025 WCC rank** and **wind-tunnel hours**.

### 2. Feature engineering

To capture **non-linear** relationships, the training script adds interaction features:

| Feature | Definition |
|--------|------------|
| **Power-to-weight ratio** | `MGU_K_Recovery_Efficiency / Weight_Over_Minimum_kg` |
| **Aero utilization** | `Active_Aero_Adaptation_Score × Wind_Tunnel_Hours_Used` |
| **Reliability risk** | `1 − PU_Reliability_Index` |

All **nine** numeric inputs (six from CSV + three engineered) are **StandardScaled** inside a **scikit-learn `Pipeline`** before **XGBoost**.

## 📂 Project structure

```
F1-2026-Championship-Predictor/
├── data/
│   ├── f1_2026_synthetic_500.csv       # Scenario-based dataset
│   └── f1_xgb_holdout_predictions.csv   # Optional: hold-out preds (after training)
├── models/
│   └── f1_xgb_model.json                # Trained booster (after training)
├── plots/
│   └── f1_xgb_feature_importance.png    # Key driver visualization (after training)
├── src/
│   ├── data_generator.py                # Physics-based scenario generator
│   └── train_model.py                   # XGBoost pipeline & RandomizedSearchCV
├── requirements.txt
└── README.md
```

> **GitHub tip:** Commit `plots/f1_xgb_feature_importance.png` (run `train_model.py` first) so the chart can be embedded in this README with `![Feature importance](plots/f1_xgb_feature_importance.png)`.

## 🚀 Getting started

### 1. Installation

```bash
git clone https://github.com/your-username/F1-2026-Championship-Predictor.git
cd F1-2026-Championship-Predictor
pip install -r requirements.txt
```

### 2. Generate data and train

```bash
# Generate the 2026 scenarios
python src/data_generator.py

# Training pipeline (includes hyperparameter tuning)
python src/train_model.py
```

Optional: faster search while experimenting:

```bash
set F1_XGB_N_ITER=25
python src/train_model.py
```

## 📊 Model performance

**Baseline metrics** (example run with **RandomizedSearchCV**, 5-fold CV, 80/20 hold-out):

| Metric | Typical value |
|--------|----------------|
| **R²** (hold-out) | **~0.64** |
| **MAE** | **~47 points** |
| **Example best params** | `max_depth: 3`, `learning_rate ≈ 0.017`, `n_estimators ≈ 280` |

### Why R² is not “94%” yet — real 2026 season context

The **~64% R²** is **not a failure of the pipeline**; it largely reflects **how the problem is set up today**:

1. **Synthetic target noise** — `Simulated_Championship_Points` is generated with **deliberate stochastic jitter** (scenario-level variance), so there is a **hard ceiling** on how tightly any model can fit **without** extra signals (e.g. explicit team identity) or a **calmer** label.
2. **2026 is still young** — in the **real** championship, only **three races** have been completed so far under the **updated regulations**. There is **not yet** enough on-track data to fully “lock in” how **ICE/ERS split, active aero, and weight** translate to **stable points** over a full season. As **more rounds** are run, **real results** can feed **better baselines**, and this project’s **metrics and priors can be refreshed** (a natural **v2.0**).

As an **IT / student project**, the emphasis is a **reproducible ML pipeline** (data → features → tuning → saved model + plots). **Accuracy is expected to improve** once there is **more than three races’ worth** of evidence under the **new rules**, and the synthetic target can be **aligned** with that reality.

## 🔮 Future scope

- **React (or similar) dashboard** to present scenarios, predictions, and feature importance.
- **v2.0:** tighter coupling to **real 2026 results** once the season progresses beyond the opening races.

## 👨‍💻 Author

**Kiran Prasad B.**  
B.Tech Information Technology | St. Joseph’s College of Engineering  
Front-end developer & ML enthusiast

- LinkedIn: [Your profile link]
- Portfolio: [Your portfolio link]

## 📜 License

This project is licensed under the **MIT License** — use it freely for your own F1 analytics.
