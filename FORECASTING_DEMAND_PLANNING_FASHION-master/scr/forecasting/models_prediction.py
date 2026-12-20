"""BƯỚC 4: Huấn luyện Ridge Regression và XGBoost để dự báo units_sold trước 1 tháng.

Chạy: python scr/forecasting/models_prediction.py   (sau scr/features/build_features.py)
Đọc:  processed_data/features.csv
Ghi:  processed_data/model_predictions.csv
Chấm điểm: scr/forecasting/evaluation.py

CÁCH HUẤN LUYỆN: "ĐI TỪNG THÁNG" (walk-forward)
    Giống hệt cách dùng thật: mỗi tháng, chỉ biết dữ liệu đến hết tháng trước rồi dự báo tháng này.

        Dự báo 2021-01:  học trên  [2012-07 ... 2020-12]
        Dự báo 2021-02:  học trên  [2012-07 ... 2021-01]
        ...
        Dự báo 2023-01:  học trên  [2012-07 ... 2022-12]   ← tháng tương lai, chưa có đáp án

    25 tháng × 2 mô hình = 50 lần huấn luyện, nên bước này chậm nhất pipeline (khoảng 3 phút).

HAI MÔ HÌNH
    Ridge   : hồi quy tuyến tính, có thêm "phanh" (alpha) để hệ số không quá lớn. Đơn giản, dễ giải thích.
    XGBoost : rất nhiều cây quyết định nhỏ, cây sau sửa lỗi của cây trước. Bắt được quan hệ phức tạp.
              objective "count:poisson" hợp với số lượng bán: không âm, nhiều số 0.
    Tham số của cả hai nằm ở mục models trong config/config.yaml.
"""
from pathlib import Path

import pandas as pd
import yaml
from sklearn.compose import make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

# ── Đường dẫn và cấu hình ─────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parents[2]
CONFIG = yaml.safe_load((ROOT / "config" / "config.yaml").read_text(encoding="utf-8"))
FEATURES = ROOT / "processed_data" / "features.csv"
OUT = ROOT / "processed_data" / "model_predictions.csv"

START = f"{CONFIG['split']['validation_year']}-01"   # tháng đầu tiên cần dự báo (2021-01)

# Các cột không đưa vào mô hình: khóa, cờ eligible và chính biến mục tiêu
NOT_FEATURES = ["product_id", "ym", "eligible", "units_sold"]

# Các cột dạng nhóm (không phải số đo). month cũng là nhóm: tháng 12 không "lớn gấp 12 lần" tháng 1.
CATEGORICAL = ["month", "category", "segment", "size", "color", "abc", "adi_class"]


def make_ridge(numeric):
    """Ridge chỉ hiểu số, không chấp nhận ô trống, và nhạy với thang đo. Nên trước khi học phải:

    - Cột số: điền ô trống bằng trung vị (SimpleImputer), rồi đưa về cùng thang đo (StandardScaler).
      Không chuẩn hóa thì cột price (hàng nghìn) sẽ lấn át cột lag_1 (hàng chục).
    - Cột nhóm: đổi mỗi giá trị thành một cột 0/1 (OneHotEncoder).
      Ví dụ category = Outdoor → is_Outdoor = 1, is_Casual = 0, ...
      handle_unknown="ignore": gặp giá trị mới chưa thấy lúc học thì cho tất cả bằng 0, không báo lỗi.
    """
    numeric_steps = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    preprocess = make_column_transformer(
        (numeric_steps, numeric),
        (OneHotEncoder(handle_unknown="ignore"), CATEGORICAL))
    return make_pipeline(preprocess, Ridge(**CONFIG["models"]["ridge"]))


def make_xgboost():
    """XGBoost tự xử lý ô trống và cột nhóm (enable_categorical), không cần chuẩn bị gì thêm."""
    return XGBRegressor(enable_categorical=True, **CONFIG["models"]["xgboost"])


def main():
    df = pd.read_csv(FEATURES)
    df = df[df.eligible].copy()                                # chỉ SKU đang hoạt động
    df[CATEGORICAL] = df[CATEGORICAL].astype("category")       # báo cho mô hình biết đây là cột nhóm

    features = df.columns.drop(NOT_FEATURES)                   # 28 cột đặc trưng
    numeric = list(features.drop(CATEGORICAL))                 # 21 cột số
    models = {"ridge": make_ridge(numeric), "xgboost": make_xgboost()}

    results = []
    months_to_forecast = sorted(df.ym[df.ym >= START].unique())   # 2021-01 ... 2023-01
    for month in months_to_forecast:
        train = df[df.ym < month]            # mọi tháng TRƯỚC tháng cần dự báo
        target = df[df.ym == month]          # các SKU của tháng cần dự báo

        result = target[["product_id", "ym", "units_sold"]].copy()
        for name, model in models.items():
            model.fit(train[features], train.units_sold)                 # học lại từ đầu
            # Ridge có thể ra số âm, nhưng không thể bán âm sản phẩm → cắt về 0
            result[name] = model.predict(target[features]).clip(min=0)
        results.append(result)
        print(f"{month}: trained on {len(train):,} rows, forecast {len(target):,} SKUs", flush=True)

    results = pd.concat(results)
    results.to_csv(OUT, index=False)

    # result lúc này là của tháng cuối cùng = tháng tương lai cần dự báo
    print(f"\nForecast total {month}:\n{result[list(models)].sum().round(0).to_string()}")
    print(f"\nSaved {OUT.relative_to(ROOT)}: {len(results):,} rows")


if __name__ == "__main__":
    main()
