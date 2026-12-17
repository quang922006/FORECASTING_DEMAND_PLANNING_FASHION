"""Huấn luyện Ridge Regression và XGBoost để dự báo units_sold trước 1 tháng.

Mỗi tháng m từ đầu năm validation: huấn luyện lại trên mọi dữ liệu trước m, rồi dự báo m.

Chạy: python scr/forecasting/train.py   (sau scr/features/build_features.py)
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
NOT_FEATURES = ["product_id", "ym", "eligible", "units_sold"]
CATEGORICAL = ["month", "category", "segment", "size", "color", "abc", "adi_class"]


def make_ridge(numeric):
    """Ridge cần số liệu đầy đủ, cùng thang đo, và nhóm được đổi thành các cột 0/1."""
    return make_pipeline(
        make_column_transformer(
            (make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
            (OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)),
        Ridge(**CONFIG["models"]["ridge"]))


def make_xgboost():
    """XGBoost tự xử lý ô trống và cột category."""
    return XGBRegressor(enable_categorical=True, **CONFIG["models"]["xgboost"])


def main():
    df = pd.read_csv(FEATURES)
    df = df[df.eligible].copy()
    df[CATEGORICAL] = df[CATEGORICAL].astype("category")
    features = df.columns.drop(NOT_FEATURES)
    models = {"ridge": make_ridge(list(features.drop(CATEGORICAL))), "xgboost": make_xgboost()}

    results = []
    for month in sorted(df.ym[df.ym >= START].unique()):
        train, target = df[df.ym < month], df[df.ym == month]
        result = target[["product_id", "ym", "units_sold"]].copy()
        for name, model in models.items():
            model.fit(train[features], train.units_sold)
            result[name] = model.predict(target[features]).clip(min=0)   # Ridge có thể ra số âm
        results.append(result)
        print(f"{month}: trained on {len(train):,} rows, forecast {len(target):,} SKUs", flush=True)

    results = pd.concat(results)
    results.to_csv(OUT, index=False)
    print(f"\nForecast total {month}:\n{result[list(models)].sum().round(0).to_string()}")
    print(f"\nSaved {OUT.relative_to(ROOT)}: {len(results):,} rows")


if __name__ == "__main__":
    main()
