"""Tính tồn kho an toàn (Safety Stock), điểm đặt hàng lại (ROP) và lượng đặt tối ưu (EOQ) cho từng SKU.

Chạy: python scr/inventory/optimization.py   (sau scr/forecasting/train.py)
Đọc:  processed_data/panel.csv, features.csv, model_predictions.csv; raw_data/Data/products.csv
Ghi:  processed_data/inventory_plan.csv
Giả định (mức phục vụ, thời gian chờ hàng, chi phí): mục inventory trong config/config.yaml
"""
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG = yaml.safe_load((ROOT / "config" / "config.yaml").read_text(encoding="utf-8"))["inventory"]
PROCESSED = ROOT / "processed_data"
PRODUCTS = ROOT / "raw_data" / "Data" / "products.csv"
OUT = PROCESSED / "inventory_plan.csv"
MODEL = "xgboost"


def eoq(annual_demand, ordering_cost, annual_holding_cost):
    """Lượng đặt mỗi lần để tổng chi phí đặt hàng và giữ hàng thấp nhất."""
    return (2 * annual_demand * ordering_cost / annual_holding_cost) ** 0.5


def safety_stock(sigma, service_level, lead_time):
    """Hàng dự phòng cho lúc bán nhiều hơn dự báo. sigma: sai số dự báo một tháng; lead_time: số tháng."""
    return NormalDist().inv_cdf(service_level) * sigma * lead_time ** 0.5


def reorder_point(monthly_demand, lead_time, safety):
    """Tồn xuống đến mức này thì đặt hàng."""
    return monthly_demand * lead_time + safety


def forecast_sigma(actual, past_forecast, forecast):
    """Sai số dự báo lớn dần theo lượng bán: sigma² = F + phi·F², phi đo từ sai số của các tháng đã qua.

    Trên 2022 (phi đo từ 2021), cách này đủ hàng sát mức 95% hơn và tốn ít tồn hơn so với tính sigma riêng từng SKU.
    """
    phi = ((actual - past_forecast) ** 2 - past_forecast).sum() / (past_forecast ** 2).sum()
    return (forecast + max(phi, 0) * forecast ** 2) ** 0.5


def check_formulas():
    """Ví dụ tính tay."""
    got = [eoq(1200, 100, 6), safety_stock(10, 0.95, 4), reorder_point(50, 2, 30)]
    if not np.allclose(got, [200, 32.897, 130], atol=1e-3):
        raise ValueError(f"inventory formulas are wrong: {got}")


def main():
    check_formulas()
    predictions = pd.read_csv(PROCESSED / "model_predictions.csv")
    month = predictions.ym.max()
    past = predictions[predictions.units_sold.notna()]
    plan = predictions[predictions.ym == month][["product_id", "ym", MODEL]].rename(columns={MODEL: "forecast"})

    panel = pd.read_csv(PROCESSED / "panel.csv", usecols=["product_id", "ym", "stock_on_hand", "cogs"])
    features = pd.read_csv(PROCESSED / "features.csv", usecols=["product_id", "ym", "rolling_mean_12"])
    products = pd.read_csv(PRODUCTS, usecols=["product_id", "product_name", "size", "color"])
    plan = (plan.merge(panel, on=["product_id", "ym"], validate="one_to_one")
                .merge(features, on=["product_id", "ym"], validate="one_to_one")
                .merge(products, on="product_id", validate="one_to_one"))

    # shortcut: chỉ có dự báo 1 tháng nên nhân thẳng với lead time; lead time trên 1 tháng thì cần dự báo xa hơn
    lead_time = CONFIG["lead_time_months"]
    sigma = forecast_sigma(past.units_sold, past[MODEL], plan.forecast)
    safety = safety_stock(sigma, CONFIG["service_level"], lead_time)
    plan["safety_stock"] = np.ceil(safety)
    plan["rop"] = np.ceil(reorder_point(plan.forecast, lead_time, safety))
    # EOQ dùng nhu cầu cả năm: trung bình 12 tháng qua, vì tháng dự báo có thể là mùa thấp điểm
    plan["eoq"] = np.ceil(eoq(plan.rolling_mean_12 * 12, CONFIG["ordering_cost"], CONFIG["holding_cost_rate"] * plan.cogs))

    plan["order_now"] = plan.stock_on_hand <= plan.rop
    # Tồn thấp hơn ROP quá nhiều thì một EOQ có thể chưa đủ kéo tồn lên lại ROP
    plan["order_qty"] = np.maximum(plan.eoq, plan.rop - plan.stock_on_hand).where(plan.order_now, 0)

    counts = ["stock_on_hand", "safety_stock", "rop", "eoq", "order_qty"]
    if plan[counts + ["forecast"]].isna().any().any() or len(plan) != (predictions.ym == month).sum():
        raise ValueError("inventory plan has missing SKUs or values")
    plan[counts] = plan[counts].astype(int)
    plan["forecast"] = plan.forecast.round(1)
    plan = plan[["product_id", "product_name", "size", "color", "forecast", *counts[:4], "order_now", "order_qty"]]
    plan.sort_values("forecast", ascending=False).to_csv(OUT, index=False)

    print(f"{month}: {len(plan):,} SKUs, {plan.order_now.sum():,} need an order now, {plan.order_qty.sum():,} units in total")
    print(plan.nlargest(5, "forecast").to_string(index=False))
    print(f"\nSaved {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
