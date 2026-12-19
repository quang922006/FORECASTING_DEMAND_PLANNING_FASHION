"""Hai baseline dự báo units_sold trước 1 tháng: MA3 và seasonal naive.

Mô hình học máy phải có wMAPE thấp hơn hai baseline này thì mới đáng dùng.
Chấm điểm: scr/forecasting/evaluation.py

Chạy: python scr/forecasting/baseline.py   (sau scr/features/build_features.py)
Đọc:  processed_data/features.csv
Ghi:  processed_data/baseline_predictions.csv
"""
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG = yaml.safe_load((ROOT / "config" / "config.yaml").read_text(encoding="utf-8"))
FEATURES = ROOT / "processed_data" / "features.csv"
OUT = ROOT / "processed_data" / "baseline_predictions.csv"

START_YEAR = CONFIG["split"]["validation_year"]   # dự báo từ năm validation trở đi
BASELINES = ["ma3", "seasonal_naive"]
COLUMNS = ["product_id", "ym", "eligible", "units_sold", "year", "lag_12", "rolling_mean_3"]


def add_baselines(df):
    """ma3: trung bình 3 tháng trước. seasonal_naive: lượng bán cùng tháng năm trước.

    SKU chưa đủ 12 tháng lịch sử thì seasonal_naive dùng tạm ma3.
    """
    # Không cần học gì: lấy thẳng từ 2 đặc trưng đã tính sẵn
    ma3 = df.rolling_mean_3
    seasonal_naive = df.lag_12.fillna(ma3)
    return df.assign(ma3=ma3, seasonal_naive=seasonal_naive)


def main():
    df = pd.read_csv(FEATURES, usecols=COLUMNS)
    to_forecast = df.eligible & (df.year >= START_YEAR)   # SKU còn bán, từ năm validation trở đi
    df = add_baselines(df[to_forecast])
    if df[BASELINES].isna().any().any():
        raise ValueError("baseline has missing forecasts")

    future = df[df.units_sold.isna()]   # chưa có số thật = tháng cần dự báo
    print(f"Forecast {', '.join(future.ym.unique())}: {len(future):,} SKUs")
    print(future[BASELINES].sum().round(0).to_string())

    df[["product_id", "ym", "units_sold"] + BASELINES].to_csv(OUT, index=False)
    print(f"\nSaved {OUT.relative_to(ROOT)}: {len(df):,} rows")


if __name__ == "__main__":
    main()
