"""Chấm điểm dự báo units_sold trên năm validation và năm test (config/config.yaml).

Chạy: python scr/forecasting/evaluation.py   (sau baseline.py và train.py)
Đọc:  processed_data/baseline_predictions.csv, model_predictions.csv
      (product_id, ym, units_sold, mỗi mô hình một cột)
Ghi:  processed_data/evaluated_validation.csv, evaluated_test.csv
"""
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG = yaml.safe_load((ROOT / "config" / "config.yaml").read_text(encoding="utf-8"))
BASELINES = ROOT / "processed_data" / "baseline_predictions.csv"
MODELS = ROOT / "processed_data" / "model_predictions.csv"

KEYS = ["product_id", "ym", "units_sold"]
SPLITS = {"Validation": str(CONFIG["split"]["validation_year"]), "Test": str(CONFIG["split"]["test_year"])}


def metrics(actual, forecast):
    """MAE, RMSE: đơn vị là số sản phẩm. wMAPE, Bias, MAPE: tỉ lệ (0.5 = 50%).

    Bias dương là dự báo thừa, âm là dự báo thiếu.
    MAPE chia cho lượng bán thật nên chỉ tính được trên các dòng có bán (actual > 0).
    """
    error = forecast - actual
    sold = actual > 0
    return {
        "MAE": error.abs().mean(),
        "RMSE": (error ** 2).mean() ** 0.5,
        "wMAPE": error.abs().sum() / actual.sum(),
        "Bias": error.sum() / actual.sum(),
        "MAPE": (error[sold].abs() / actual[sold]).mean(),
    }


def check_metrics():
    """Ví dụ tính tay: sai số là +2, -5, +3."""
    got = metrics(pd.Series([0, 10, 10]), pd.Series([2, 5, 13]))
    want = {"MAE": 10 / 3, "RMSE": (38 / 3) ** 0.5, "wMAPE": 0.5, "Bias": 0.0, "MAPE": 0.4}
    if any(abs(got[k] - want[k]) > 1e-9 for k in want):
        raise ValueError(f"metrics are wrong: {got}")


def main():
    check_metrics()
    baselines, models = pd.read_csv(BASELINES), pd.read_csv(MODELS)
    df = baselines.merge(models, on=KEYS, validate="one_to_one")
    if not len(df) == len(baselines) == len(models):
        raise ValueError("prediction files cover different rows: rerun baseline.py and train.py")
    for label, year in SPLITS.items():
        part = df[df.ym.str.startswith(year)]
        print(f"\n{label} {year}: {len(part):,} rows, {(part.units_sold == 0).mean():.1%} with no sales (not in MAPE)")
        table = pd.DataFrame([{"year": year, "model": m, **metrics(part.units_sold, part[m])}
                              for m in df.columns.drop(KEYS)]).round(4)
        print(table.drop(columns="year").to_string(index=False))
        out = ROOT / "processed_data" / f"evaluated_{label.lower()}.csv"
        table.to_csv(out, index=False)
        print(f"Saved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
