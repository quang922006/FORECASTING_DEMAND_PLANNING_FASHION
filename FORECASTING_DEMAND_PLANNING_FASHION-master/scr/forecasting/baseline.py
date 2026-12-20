"""BƯỚC 3: Hai baseline dự báo units_sold trước 1 tháng: MA3 và seasonal naive.

Chạy: python scr/forecasting/baseline.py   (sau scr/features/build_features.py)
Đọc:  processed_data/features.csv
Ghi:  processed_data/baseline_predictions.csv
Chấm điểm: scr/forecasting/evaluation.py

BASELINE LÀ GÌ, VÌ SAO CẦN?
    Baseline là cách dự báo đơn giản nhất mà ai cũng làm được bằng Excel.
    Mô hình học máy (bước 4) phải có sai số wMAPE THẤP HƠN baseline thì mới đáng dùng.
    Nếu không thắng được baseline, mô hình phức tạp chỉ tốn công mà không có ích.

    ma3            : trung bình 3 tháng gần nhất.  Ví dụ bán 4, 6, 8 → dự báo tháng sau là 6.
    seasonal_naive : bằng lượng bán cùng tháng năm ngoái. Ví dụ 01/2022 bán 10 → dự báo 01/2023 là 10.
"""
from pathlib import Path

import pandas as pd
import yaml

# ── Đường dẫn và cấu hình ─────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parents[2]
CONFIG = yaml.safe_load((ROOT / "config" / "config.yaml").read_text(encoding="utf-8"))
FEATURES = ROOT / "processed_data" / "features.csv"
OUT = ROOT / "processed_data" / "baseline_predictions.csv"

START_YEAR = CONFIG["split"]["validation_year"]   # dự báo từ năm validation (2021) trở đi
BASELINES = ["ma3", "seasonal_naive"]


def add_baselines(df):
    """Thêm 2 cột dự báo baseline. Không cần tính lại: cả hai đã có sẵn trong features.csv.

    ma3            = rolling_mean_3 (trung bình 3 tháng trước)
    seasonal_naive = lag_12 (cùng tháng năm trước). SKU chưa đủ 12 tháng lịch sử
                     thì lag_12 trống, khi đó dùng tạm ma3.
    """
    return df.assign(ma3=df.rolling_mean_3, seasonal_naive=df.lag_12.fillna(df.rolling_mean_3))


def main():
    # Chỉ đọc các cột cần dùng cho nhanh (features.csv khá nặng, khoảng 35 MB)
    cols = ["product_id", "ym", "eligible", "units_sold", "year", "lag_12", "rolling_mean_3"]
    df = pd.read_csv(FEATURES, usecols=cols)

    # Chỉ dự báo SKU đang hoạt động (eligible), từ năm validation trở đi
    df = add_baselines(df[df.eligible & (df.year >= START_YEAR)])
    if df[BASELINES].isna().any().any():
        raise ValueError("baseline has missing forecasts")

    # In tổng dự báo của tháng tương lai (tháng chưa có units_sold)
    future = df[df.units_sold.isna()]
    print(f"Forecast {', '.join(future.ym.unique())}: {len(future):,} SKUs")
    print(future[BASELINES].sum().round(0).to_string())

    df[["product_id", "ym", "units_sold"] + BASELINES].to_csv(OUT, index=False)
    print(f"\nSaved {OUT.relative_to(ROOT)}: {len(df):,} rows")


if __name__ == "__main__":
    main()
