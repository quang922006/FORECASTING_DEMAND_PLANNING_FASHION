"""Huấn luyện Ridge Regression và XGBoost để dự báo units_sold trước 1 tháng.

Mỗi tháng m từ đầu năm validation: huấn luyện lại trên mọi dữ liệu trước m, rồi dự báo m.

Chạy: python scr/forecasting/models_prediction.py   (sau scr/features/build_features.py)
Đọc:  processed_data/features.csv
Ghi:  processed_data/model_predictions.csv
Chấm điểm: scr/forecasting/evaluation.py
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

ROOT = Path(__file__).resolve().parents[2]
CONFIG = yaml.safe_load((ROOT / "config" / "config.yaml").read_text(encoding="utf-8"))
FEATURES = ROOT / "processed_data" / "features.csv"
OUT = ROOT / "processed_data" / "model_predictions.csv"

START = f"{CONFIG['split']['validation_year']}-01"   # tháng đầu tiên cần dự báo (đầu validation)
NOT_FEATURES = ["product_id", "ym", "eligible", "units_sold"]   # không đưa vào X; units_sold là đáp án y
CATEGORICAL = ["month", "category", "segment", "size", "color", "abc", "adi_class"]


def make_ridge(numeric):
    """Ridge cần số liệu đầy đủ, cùng thang đo, và nhóm được đổi thành các cột 0/1."""
    numeric_steps = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())   # điền ô trống, rồi chuẩn hóa
    categorical_steps = OneHotEncoder(handle_unknown="ignore")                         # mỗi nhóm một cột 0/1
    preprocess = make_column_transformer((numeric_steps, numeric), (categorical_steps, CATEGORICAL))
    return make_pipeline(preprocess, Ridge(**CONFIG["models"]["ridge"]))   # tham số lấy từ config


def make_xgboost():
    """XGBoost tự xử lý ô trống và cột category."""
    return XGBRegressor(enable_categorical=True, **CONFIG["models"]["xgboost"])   # tham số lấy từ config


def load_data():
    """Đọc đặc trưng, chỉ giữ SKU còn bán, đổi các cột nhóm về kiểu category (CSV không lưu kiểu này)."""
    df = pd.read_csv(FEATURES)
    df = df[df.eligible].copy()
    df[CATEGORICAL] = df[CATEGORICAL].astype("category")
    return df


def main():
    df = load_data()
    features = df.columns.drop(NOT_FEATURES)   # 28 cột đặc trưng = X
    numeric = list(features.drop(CATEGORICAL))
    models = {"ridge": make_ridge(numeric), "xgboost": make_xgboost()}

    months = sorted(df.ym[df.ym >= START].unique())   # 2021-01 ... 2023-01
    monthly_results = []
    for month in months:
        train = df[df.ym < month]          # mọi thứ TRƯỚC tháng đang dự báo
        to_predict = df[df.ym == month]    # các SKU CỦA tháng đó
        result = to_predict[["product_id", "ym", "units_sold"]].copy()   # giữ đáp án thật để chấm điểm sau
        for name, model in models.items():
            model.fit(train[features], train.units_sold)
            result[name] = model.predict(to_predict[features]).clip(min=0)   # Ridge có thể ra số âm
        monthly_results.append(result)
        print(f"{month}: trained on {len(train):,} rows, forecast {len(to_predict):,} SKUs", flush=True)

    results = pd.concat(monthly_results)
    results.to_csv(OUT, index=False)

    forecast_month, forecast = months[-1], monthly_results[-1]   # tháng cuối = tháng cần dự báo thật
    print(f"\nForecast total {forecast_month}:\n{forecast[list(models)].sum().round(0).to_string()}")
    print(f"\nSaved {OUT.relative_to(ROOT)}: {len(results):,} rows")


if __name__ == "__main__":
    main()
