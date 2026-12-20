"""BƯỚC 5: Chấm điểm dự báo units_sold trên năm validation và năm test (config/config.yaml).

Chạy: python scr/forecasting/evaluation.py   (sau baseline.py và models_prediction.py)
Đọc:  processed_data/baseline_predictions.csv, model_predictions.csv
      (product_id, ym, units_sold, mỗi mô hình một cột)
Ghi:  processed_data/evaluated_validation.csv, evaluated_test.csv

VALIDATION VÀ TEST KHÁC NHAU THẾ NÀO?
    Validation (2021): dùng để SO SÁNH và CHỌN mô hình.
    Test (2022)      : chỉ chấm điểm lần cuối, sau khi đã chọn xong. Không dùng để chỉnh mô hình,
                       nếu không điểm test sẽ đẹp giả tạo.

5 THƯỚC ĐO (với mọi thước đo: càng thấp càng tốt, trừ Bias: càng gần 0 càng tốt)
    MAE   : sai trung bình bao nhiêu sản phẩm mỗi dòng (SKU-tháng).
    RMSE  : giống MAE nhưng phạt nặng các lần sai lớn.
    wMAPE : tổng sai số / tổng lượng bán. 0,37 = sai khoảng 37% so với tổng bán. THƯỚC ĐO CHÍNH.
    Bias  : dương = dự báo thừa (tồn đọng hàng), âm = dự báo thiếu (dễ hết hàng).
    MAPE  : sai bao nhiêu % trung bình mỗi dòng. Chỉ tính được ở dòng có bán (không chia cho 0).
"""
from pathlib import Path

import pandas as pd
import yaml

# ── Đường dẫn và cấu hình ─────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parents[2]
CONFIG = yaml.safe_load((ROOT / "config" / "config.yaml").read_text(encoding="utf-8"))
BASELINES = ROOT / "processed_data" / "baseline_predictions.csv"
MODELS = ROOT / "processed_data" / "model_predictions.csv"

KEYS = ["product_id", "ym", "units_sold"]      # cột chung của 2 file; các cột còn lại là dự báo của từng mô hình
SPLITS = {"Validation": str(CONFIG["split"]["validation_year"]), "Test": str(CONFIG["split"]["test_year"])}


def metrics(actual, forecast):
    """Tính 5 thước đo. MAE, RMSE: đơn vị là số sản phẩm. wMAPE, Bias, MAPE: tỉ lệ (0.5 = 50%).

    Bias dương là dự báo thừa, âm là dự báo thiếu.
    MAPE chia cho lượng bán thật nên chỉ tính được trên các dòng có bán (actual > 0).
    """
    error = forecast - actual            # dương = dự báo thừa, âm = dự báo thiếu
    sold = actual > 0
    return {
        "MAE": error.abs().mean(),
        "RMSE": (error ** 2).mean() ** 0.5,
        "wMAPE": error.abs().sum() / actual.sum(),
        "Bias": error.sum() / actual.sum(),       # sai thừa và sai thiếu bù trừ cho nhau
        "MAPE": (error[sold].abs() / actual[sold]).mean(),
    }


def check_metrics():
    """Tự kiểm tra hàm metrics bằng một ví dụ tính tay.

    Bán thật 0, 10, 10; dự báo 2, 5, 13 → sai số +2, −5, +3.
      MAE   = (2 + 5 + 3) / 3         = 10/3
      RMSE  = √((4 + 25 + 9) / 3)     = √(38/3)
      wMAPE = (2 + 5 + 3) / (0+10+10) = 0,5
      Bias  = (2 − 5 + 3) / 20        = 0
      MAPE  = (5/10 + 3/10) / 2       = 0,4   (bỏ dòng đầu vì bán thật = 0)
    """
    got = metrics(pd.Series([0, 10, 10]), pd.Series([2, 5, 13]))
    want = {"MAE": 10 / 3, "RMSE": (38 / 3) ** 0.5, "wMAPE": 0.5, "Bias": 0.0, "MAPE": 0.4}
    if any(abs(got[k] - want[k]) > 1e-9 for k in want):
        raise ValueError(f"metrics are wrong: {got}")


def main():
    check_metrics()

    # Ghép dự báo của baseline và mô hình theo từng SKU-tháng
    baselines, models = pd.read_csv(BASELINES), pd.read_csv(MODELS)
    df = baselines.merge(models, on=KEYS, validate="one_to_one")
    # Hai file phải có đúng cùng các dòng. Lệch nghĩa là một bước chạy lại mà bước kia chưa.
    if not len(df) == len(baselines) == len(models):
        raise ValueError("prediction files cover different rows: rerun baseline.py and models_prediction.py")

    model_names = df.columns.drop(KEYS)          # ma3, seasonal_naive, ridge, xgboost
    for label, year in SPLITS.items():
        part = df[df.ym.str.startswith(year)]   # chỉ các tháng của năm đó
        print(f"\n{label} {year}: {len(part):,} rows, {(part.units_sold == 0).mean():.1%} with no sales (not in MAPE)")

        # Bảng điểm: mỗi mô hình một dòng
        table = pd.DataFrame([{"year": year, "model": m, **metrics(part.units_sold, part[m])}
                              for m in model_names]).round(4)
        print(table.drop(columns="year").to_string(index=False))

        out = ROOT / "processed_data" / f"evaluated_{label.lower()}.csv"
        table.to_csv(out, index=False)
        print(f"Saved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
