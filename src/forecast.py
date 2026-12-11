"""One-step PM2.5 forecast from a city's daily series.

The diffusion notebook can train on CUDA when PyTorch sees a GPU. This script
is the piece you can run without that notebook: persistence versus a small
ridge regression on lagged PM2.5. It uses NumPy only.
"""

import argparse
import csv

import numpy as np


def load_pm25(path, city):
    values = []
    with open(path, newline="") as handle:
        for row in csv.DictReader(handle):
            if row.get("City") != city:
                continue
            raw = (row.get("PM2.5") or "").strip()
            if not raw:
                continue
            values.append(float(raw))
    return values


def persistence_rmse(values):
    series = np.asarray(values, dtype=float)
    if series.size < 4:
        raise ValueError("need at least 4 observations")
    error = series[1:] - series[:-1]
    return float(np.sqrt(np.mean(error ** 2)))


def ridge_forecast_rmse(values, lag=3, lam=1.0, holdout=0.2):
    """Fit y_t from the previous `lag` days and return holdout RMSE."""
    series = np.asarray(values, dtype=float)
    if series.size < lag + 8:
        raise ValueError("series is too short for a lag regression")
    rows = []
    targets = []
    for index in range(lag, series.size):
        rows.append(series[index - lag : index])
        targets.append(series[index])
    features = np.asarray(rows)
    targets = np.asarray(targets)
    split = max(lag, int(len(targets) * (1 - holdout)))
    train_x, test_x = features[:split], features[split:]
    train_y, test_y = targets[:split], targets[split:]
    gram = train_x.T @ train_x + lam * np.eye(lag)
    beta = np.linalg.solve(gram, train_x.T @ train_y)
    predicted = test_x @ beta
    return float(np.sqrt(np.mean((predicted - test_y) ** 2)))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Compare persistence and ridge forecasts for one city.")
    parser.add_argument("--csv", default="data/city_day.csv")
    parser.add_argument("--city", default="Delhi")
    args = parser.parse_args(argv)
    values = load_pm25(args.csv, args.city)
    print(f"{args.city} days={len(values)}")
    print(f"persistence_rmse={persistence_rmse(values):.3f}")
    print(f"ridge_rmse={ridge_forecast_rmse(values):.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
