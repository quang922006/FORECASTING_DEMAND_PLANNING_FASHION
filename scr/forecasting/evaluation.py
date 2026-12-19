"""Chấm điểm dự báo units_sold trên năm validation và năm test (config/config.yaml).

Chạy: python scr/forecasting/evaluation.py   (sau baseline.py và models_prediction.py)
Đọc:  processed_data/baseline_predictions.csv, model_predictions.csv
      (product_id, ym, units_sold, mỗi mô hình một cột)
Ghi:  processed_data/evaluated_validation.csv, evaluated_test.csv
"""
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG = yaml.safe_load((ROOT / "config" / "config.yaml").read_text(encoding="utf-8"))
PROCESSED = ROOT / "processed_data"
BASELINES = PROCESSED / "baseline_predictions.csv"   # ma3, seasonal_naive
MODELS = PROCESSED / "model_predictions.csv"         # ridge, xgboost

KEYS = ["product_id", "ym", "units_sold"]
SPLITS = {"Validation": str(CONFIG["split"]["validation_year"]), "Test": str(CONFIG["split"]["test_year"])}


def metrics(actual, forecast):
    """MAE, RMSE: đơn vị là số sản phẩm. wMAPE, Bias, MAPE: tỉ lệ (0.5 = 50%).

    Bias dương là dự báo thừa, âm là dự báo thiếu.
    MAPE chia cho lượng bán thật nên chỉ tính được trên các dòng có bán (actual > 0).
    """
    error = forecast - actual   # dương = đoán thừa, âm = đoán thiếu
    sold = actual > 0
    return {
        "MAE": error.abs().mean(),                           # mỗi dòng lệch trung bình bao nhiêu cái
        "RMSE": (error ** 2).mean() ** 0.5,                  # như MAE nhưng phạt nặng lần sai lớn
        "wMAPE": error.abs().sum() / actual.sum(),           # tổng lệch / tổng bán
        "Bias": error.sum() / actual.sum(),                  # thừa và thiếu bù trừ: lệch về phía nào
        "MAPE": (error[sold].abs() / actual[sold]).mean(),   # % sai trung bình của các dòng có bán
    }


def check_metrics():
    """Ví dụ tính tay: sai số là +2, -5, +3."""
    got = metrics(pd.Series([0, 10, 10]), pd.Series([2, 5, 13]))
    want = {"MAE": 10 / 3, "RMSE": (38 / 3) ** 0.5, "wMAPE": 0.5, "Bias": 0.0, "MAPE": 0.4}
    if any(abs(got[k] - want[k]) > 1e-9 for k in want):
        raise ValueError(f"metrics are wrong: {got}")


def load_predictions():
    """Một bảng: mỗi dòng SKU-tháng có đáp án và dự báo của mọi mô hình."""
    baselines, models = pd.read_csv(BASELINES), pd.read_csv(MODELS)
    df = baselines.merge(models, on=KEYS, validate="one_to_one")
    # Hai file phải có đúng cùng các dòng, nếu không thì so sánh không công bằng
    if not len(df) == len(baselines) == len(models):
        raise ValueError("prediction files cover different rows: rerun baseline.py and models_prediction.py")
    return df


def score(df, year):
    """Bảng điểm của một năm: mỗi mô hình một dòng."""
    part = df[df.ym.str.startswith(year)]
    rows = [{"year": year, "model": model, **metrics(part.units_sold, part[model])}
            for model in df.columns.drop(KEYS)]
    return part, pd.DataFrame(rows).round(4)


def main():
    check_metrics()
    df = load_predictions()
    for label, year in SPLITS.items():
        part, table = score(df, year)
        print(f"\n{label} {year}: {len(part):,} rows, {(part.units_sold == 0).mean():.1%} with no sales (not in MAPE)")
        print(table.drop(columns="year").to_string(index=False))

        out = PROCESSED / f"evaluated_{label.lower()}.csv"   # evaluated_validation.csv / evaluated_test.csv
        table.to_csv(out, index=False)
        print(f"Saved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
