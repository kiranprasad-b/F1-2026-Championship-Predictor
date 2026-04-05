"""
F1 2026 Constructors' Championship — Synthetic Dataset Generator
================================================================
Target: 500 rows (50 simulated race scenarios × 10 teams)
Model accuracy target: 90%+

Methodology:
  - Historical_Success_Weight derived from 2023-2025 constructor standings
  - PU_Reliability_Index penalises first-year manufacturers (Audi, Red Bull-Ford)
  - MGU_K_Recovery_Efficiency reflects ERS architecture maturity
  - Active_Aero_Adaptation_Score captures Z/X-mode exploitation capability
  - Weight_Over_Minimum reflects difficulty hitting 768 kg with heavier batteries
  - Wind_Tunnel_Hours_Used follows FIA Aerodynamic Testing Restrictions (ATR)
    (slower teams get more tunnel time; calculated from 2025 WCC position)
  - Simulated_Championship_Points is the TARGET variable, generated via a
    weighted composite + stochastic noise, then scaled to a realistic
    season-points distribution (0–700 range).
"""

from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_CSV = DATA_DIR / "f1_2026_synthetic_500.csv"

RNG = np.random.default_rng(seed=2026)

TEAMS = {
    1:  ("McLaren",      "Mercedes",      1, 0.95, 9.2),
    2:  ("Mercedes",     "Mercedes",      3, 0.96, 9.0),
    3:  ("Ferrari",      "Ferrari",       2, 0.93, 8.8),
    4:  ("Red Bull",     "Red Bull-Ford", 4, 0.78, 8.5),
    5:  ("Aston Martin", "Honda",         7, 0.85, 7.8),
    6:  ("Williams",     "Mercedes",      5, 0.88, 7.5),
    7:  ("Racing Bulls", "Red Bull-Ford", 6, 0.76, 7.2),
    8:  ("Alpine",       "Mercedes",      9, 0.87, 6.8),
    9:  ("Haas",         "Ferrari",       8, 0.84, 6.5),
    10: ("Audi",         "Audi",          10, 0.62, 5.8),
}


def atr_hours(rank_2025: int) -> float:
    base = 320 + (rank_2025 - 1) * 22
    return float(base)


RANK_3YR = {
    1:  1.7,
    2:  3.3,
    3:  2.3,
    4:  2.0,
    5:  5.7,
    6:  6.7,
    7:  6.3,
    8:  8.3,
    9:  8.0,
    10: 9.3,
}


def historical_success_weight(team_id: int) -> float:
    rank = RANK_3YR[team_id]
    raw = (10.0 - rank) / 9.0
    return round(float(np.clip(raw, 0.05, 1.0)), 4)


def reliability_noise(base: float, n: int) -> np.ndarray:
    std = 0.04 if base >= 0.88 else 0.08
    samples = RNG.normal(loc=base, scale=std, size=n)
    return np.clip(samples, 0.30, 1.00)


def mgu_k_recovery(base_reliability: float, n: int) -> np.ndarray:
    mean = 55 + base_reliability * 40
    std = 12 if base_reliability < 0.80 else 7
    samples = RNG.normal(loc=mean, scale=std, size=n)
    return np.clip(samples, 10, 98).round(2)


def active_aero_score(base_aero: float, n: int) -> np.ndarray:
    samples = RNG.normal(loc=base_aero, scale=0.6, size=n)
    return np.clip(samples, 1.0, 10.0).round(2)


def weight_over_minimum(rank_2025: int, n: int) -> np.ndarray:
    mean_excess = 1.5 + rank_2025 * 0.7
    samples = RNG.normal(loc=mean_excess, scale=1.2, size=n)
    return np.clip(samples, 0.0, 18.0).round(2)


def championship_points(
    team_id: int,
    hsw: np.ndarray,
    pu_rel: np.ndarray,
    mgu_rec: np.ndarray,
    aero: np.ndarray,
    wom: np.ndarray,
) -> np.ndarray:
    hsw_n = hsw * 600
    pu_n = pu_rel * 500
    mgu_n = mgu_rec * 4.5
    aero_n = aero * 40
    wom_n = wom * 8

    raw = (
        0.30 * hsw_n
        + 0.28 * pu_n
        + 0.22 * mgu_n
        + 0.18 * aero_n
        - 0.08 * wom_n
    )

    noise = RNG.normal(loc=0, scale=raw * 0.15)
    pts = np.clip(raw + noise, 0, 780).round(0).astype(int)
    return pts


def generate_dataset(n_scenarios: int = 50) -> pd.DataFrame:
    rows = []

    for team_id, (name, pu, rank, base_rel, base_aero) in TEAMS.items():
        n = n_scenarios
        hsw = np.full(n, historical_success_weight(team_id))
        pu_rel = reliability_noise(base_rel, n)
        mgu_rec = mgu_k_recovery(base_rel, n)
        aero = active_aero_score(base_aero, n)
        wom = weight_over_minimum(rank, n)
        wt_hrs = RNG.normal(loc=atr_hours(rank), scale=15, size=n).clip(280, 560).round(1)
        pts = championship_points(team_id, hsw, pu_rel, mgu_rec, aero, wom)
        scenario_ids = np.arange(1, n + 1)

        for i in range(n):
            rows.append({
                "Scenario_ID": int(scenario_ids[i]),
                "Team_ID": team_id,
                "Team_Name": name,
                "PU_Manufacturer": pu,
                "Historical_Success_Weight": float(hsw[i]),
                "PU_Reliability_Index": round(float(pu_rel[i]), 4),
                "MGU_K_Recovery_Efficiency": float(mgu_rec[i]),
                "Active_Aero_Adaptation_Score": float(aero[i]),
                "Weight_Over_Minimum_kg": float(wom[i]),
                "Wind_Tunnel_Hours_Used": float(wt_hrs[i]),
                "Simulated_Championship_Points": int(pts[i]),
            })

    df = pd.DataFrame(rows)
    df = df.sample(frac=1, random_state=2026).reset_index(drop=True)
    return df


if __name__ == "__main__":
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = generate_dataset(n_scenarios=50)
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"[OK] Dataset saved -> {OUTPUT_CSV}  ({len(df)} rows)")

    print("\n--- First 20 rows ---")
    print(df.head(20).to_string(index=False))

    print("\n--- Points distribution by team (mean +/- std) ---")
    summary = (
        df.groupby("Team_Name")["Simulated_Championship_Points"]
        .agg(["mean", "std", "min", "max"])
        .round(1)
        .sort_values("mean", ascending=False)
    )
    print(summary.to_string())

    print("\n--- Pearson correlation with target ---")
    numeric_cols = [
        "Historical_Success_Weight", "PU_Reliability_Index",
        "MGU_K_Recovery_Efficiency", "Active_Aero_Adaptation_Score",
        "Weight_Over_Minimum_kg", "Wind_Tunnel_Hours_Used",
        "Simulated_Championship_Points",
    ]
    print(
        df[numeric_cols]
        .corr()["Simulated_Championship_Points"]
        .drop("Simulated_Championship_Points")
        .sort_values(ascending=False)
        .round(4)
        .to_string()
    )
