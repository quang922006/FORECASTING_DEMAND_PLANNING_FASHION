"""Tính tồn kho an toàn (Safety Stock), điểm đặt hàng lại (ROP) và lượng đặt tối ưu (EOQ) cho từng SKU.

Chạy: python scr/inventory/optimization.py   (sau scr/forecasting/models_prediction.py)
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
MODEL = "xgboost"   # dùng dự báo của mô hình nào

COUNT_COLUMNS = ["stock_on_hand", "safety_stock", "rop", "eoq", "order_qty"]   # các cột là số cái, làm tròn thành số nguyên
OUTPUT_COLUMNS = ["product_id", "product_name", "size", "color", "forecast",
                  "stock_on_hand", "safety_stock", "rop", "eoq", "order_now", "order_qty"]


def eoq(annual_demand, ordering_cost, annual_holding_cost):
    """Lượng đặt mỗi lần để tổng chi phí đặt hàng và giữ hàng thấp nhất."""
    return (2 * annual_demand * ordering_cost / annual_holding_cost) ** 0.5


def safety_stock(sigma, service_level, lead_time):
    """Hàng dự phòng cho lúc bán nhiều hơn dự báo. sigma: sai số dự báo một tháng; lead_time: số tháng."""
    z = NormalDist().inv_cdf(service_level)   # 95% -> 1,645
    return z * sigma * lead_time ** 0.5


def reorder_point(monthly_demand, lead_time, safety):
    """Tồn xuống đến mức này thì đặt hàng."""
    return monthly_demand * lead_time + safety


def forecast_sigma(actual, past_forecast, forecast):
    """Sai số dự báo lớn dần theo lượng bán: sigma² = F + phi·F², phi đo từ sai số của các tháng đã qua.

    Trên 2022 (phi đo từ 2021), cách này đủ hàng sát mức 95% hơn và tốn ít tồn hơn so với tính sigma riêng từng SKU.
    """
    squared_error = (actual - past_forecast) ** 2
    phi = (squared_error - past_forecast).sum() / (past_forecast ** 2).sum()
    phi = max(phi, 0)
    return (forecast + phi * forecast ** 2) ** 0.5


def check_formulas():
    """Ví dụ tính tay."""
    # EOQ: căn(2×1200×100/6) = 200 | SS: 1,645×10×căn(4) = 32,897 | ROP: 50×2 + 30 = 130
    got = [eoq(1200, 100, 6), safety_stock(10, 0.95, 4), reorder_point(50, 2, 30)]
    if not np.allclose(got, [200, 32.897, 130], atol=1e-3):
        raise ValueError(f"inventory formulas are wrong: {got}")


def load_plan(predictions, month):
    """Mỗi SKU của tháng cần dự báo một dòng: dự báo, tồn kho, giá vốn, bán TB 12 tháng, tên sản phẩm."""
    plan = predictions[predictions.ym == month][["product_id", "ym", MODEL]].rename(columns={MODEL: "forecast"})
    panel = pd.read_csv(PROCESSED / "panel.csv", usecols=["product_id", "ym", "stock_on_hand", "cogs"])
    features = pd.read_csv(PROCESSED / "features.csv", usecols=["product_id", "ym", "rolling_mean_12"])
    products = pd.read_csv(PRODUCTS, usecols=["product_id", "product_name", "size", "color"])

    plan = plan.merge(panel, on=["product_id", "ym"], validate="one_to_one")
    plan = plan.merge(features, on=["product_id", "ym"], validate="one_to_one")
    plan = plan.merge(products, on="product_id", validate="one_to_one")
    return plan


def main():
    check_formulas()
    predictions = pd.read_csv(PROCESSED / "model_predictions.csv")
    month = predictions.ym.max()                          # tháng cần dự báo
    past = predictions[predictions.units_sold.notna()]    # các tháng đã có số thật, để đo sai số
    plan = load_plan(predictions, month)

    # Safety Stock và ROP: khi nào đặt
    # shortcut: chỉ có dự báo 1 tháng nên nhân thẳng với lead time; lead time trên 1 tháng thì cần dự báo xa hơn
    lead_time = CONFIG["lead_time_months"]
    sigma = forecast_sigma(past.units_sold, past[MODEL], plan.forecast)
    safety = safety_stock(sigma, CONFIG["service_level"], lead_time)
    plan["safety_stock"] = np.ceil(safety)   # làm tròn lên: không giữ được nửa cái
    plan["rop"] = np.ceil(reorder_point(plan.forecast, lead_time, safety))

    # EOQ: mỗi lần đặt bao nhiêu
    # EOQ dùng nhu cầu cả năm: trung bình 12 tháng qua, vì tháng dự báo có thể là mùa thấp điểm
    annual_demand = plan.rolling_mean_12 * 12
    holding_cost = CONFIG["holding_cost_rate"] * plan.cogs   # phí giữ 1 cái trong 1 năm
    plan["eoq"] = np.ceil(eoq(annual_demand, CONFIG["ordering_cost"], holding_cost))

    # Quyết định: tồn đã xuống tới ROP thì đặt
    plan["order_now"] = plan.stock_on_hand <= plan.rop
    # Tồn thấp hơn ROP quá nhiều thì một EOQ có thể chưa đủ kéo tồn lên lại ROP
    order_qty = np.maximum(plan.eoq, plan.rop - plan.stock_on_hand)
    plan["order_qty"] = order_qty.where(plan.order_now, 0)   # không cần đặt thì 0

    if plan[COUNT_COLUMNS + ["forecast"]].isna().any().any() or len(plan) != (predictions.ym == month).sum():
        raise ValueError("inventory plan has missing SKUs or values")
    plan[COUNT_COLUMNS] = plan[COUNT_COLUMNS].astype(int)
    plan["forecast"] = plan.forecast.round(1)
    plan = plan[OUTPUT_COLUMNS]
    plan.sort_values("forecast", ascending=False).to_csv(OUT, index=False)

    print(f"{month}: {len(plan):,} SKUs, {plan.order_now.sum():,} need an order now, {plan.order_qty.sum():,} units in total")
    print(plan.nlargest(5, "forecast").to_string(index=False))
    print(f"\nSaved {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
