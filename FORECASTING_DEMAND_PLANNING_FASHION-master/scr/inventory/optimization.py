"""BƯỚC 7: Tính tồn kho an toàn (Safety Stock), điểm đặt hàng lại (ROP) và lượng đặt tối ưu (EOQ) cho từng SKU.

Chạy: python scr/inventory/optimization.py   (sau scr/forecasting/models_prediction.py)
Đọc:  processed_data/panel.csv, features.csv, model_predictions.csv; raw_data/Data/products.csv
Ghi:  processed_data/inventory_plan.csv
Giả định (mức phục vụ, thời gian chờ hàng, chi phí): mục inventory trong config/config.yaml

3 CON SỐ CHO MỖI SKU, VÍ DỤ SKU DỰ BÁO BÁN 40 CÁI/THÁNG, CHỜ HÀNG 1 THÁNG
    Safety stock (SS) : hàng dự phòng cho lúc bán nhiều hơn dự báo.  Ví dụ 23 cái.
    ROP               : tồn xuống đến mức này thì đặt hàng.
                        = bán trong lúc chờ hàng về + dự phòng = 40 × 1 + 23 = 63 cái.
    EOQ               : mỗi lần đặt bao nhiêu để tổng chi phí thấp nhất.
                        Đặt ít thì phải đặt nhiều lần (tốn phí đặt hàng),
                        đặt nhiều thì hàng nằm kho lâu (tốn phí giữ hàng). EOQ là điểm cân bằng.

    Quyết định: tồn hiện tại ≤ ROP → đặt hàng ngay (order_now), đặt order_qty cái.
"""
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd
import yaml

# ── Đường dẫn và cấu hình ─────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parents[2]
CONFIG = yaml.safe_load((ROOT / "config" / "config.yaml").read_text(encoding="utf-8"))["inventory"]
PROCESSED = ROOT / "processed_data"
PRODUCTS = ROOT / "raw_data" / "Data" / "products.csv"
OUT = PROCESSED / "inventory_plan.csv"
MODEL = "xgboost"          # dùng dự báo của mô hình tốt nhất (wMAPE thấp nhất ở bước 5)


def eoq(annual_demand, ordering_cost, annual_holding_cost):
    """Lượng đặt mỗi lần để tổng chi phí đặt hàng và giữ hàng thấp nhất (công thức Wilson).

    EOQ = √(2 × nhu cầu cả năm × chi phí mỗi lần đặt / chi phí giữ 1 sản phẩm trong 1 năm)
    """
    return (2 * annual_demand * ordering_cost / annual_holding_cost) ** 0.5


def safety_stock(sigma, service_level, lead_time):
    """Hàng dự phòng cho lúc bán nhiều hơn dự báo. sigma: sai số dự báo một tháng; lead_time: số tháng.

    SS = z × sigma × √lead_time
    z: số độ lệch chuẩn ứng với mức phục vụ. Mức 95% → z ≈ 1,645
       (95% khả năng lượng bán không vượt quá dự báo + z × sigma).
    √lead_time: chờ hàng càng lâu thì càng bất định, nhưng sai số các tháng bù trừ một phần,
                nên tăng theo căn bậc hai chứ không tăng tuyến tính.
    """
    return NormalDist().inv_cdf(service_level) * sigma * lead_time ** 0.5


def reorder_point(monthly_demand, lead_time, safety):
    """Tồn xuống đến mức này thì đặt hàng = lượng bán trong lúc chờ hàng về + hàng dự phòng."""
    return monthly_demand * lead_time + safety


def forecast_sigma(actual, past_forecast, forecast):
    """Ước lượng sai số dự báo (sigma) cho từng SKU: SKU bán càng nhiều thì sai số tuyệt đối càng lớn.

    Công thức: sigma² = F + phi × F²   (F: dự báo của SKU)
      - Phần F      : sai số tự nhiên của số đếm (giống phân phối Poisson).
      - Phần phi×F² : sai số thêm, phi đo từ sai số thật của mọi tháng đã qua.
                      phi < 0 nghĩa là sai ít hơn Poisson, khi đó lấy 0.

    Trên 2022 (phi đo từ 2021), cách này đủ hàng sát mức 95% hơn và tốn ít tồn hơn so với tính sigma riêng từng SKU.
    """
    phi = ((actual - past_forecast) ** 2 - past_forecast).sum() / (past_forecast ** 2).sum()
    return (forecast + max(phi, 0) * forecast ** 2) ** 0.5


def check_formulas():
    """Tự kiểm tra 3 công thức bằng ví dụ tính tay.

    EOQ: √(2 × 1200 × 100 / 6)  = √40000      = 200
    SS : 1,645 × 10 × √4        = 1,645 × 20   ≈ 32,897
    ROP: 50 × 2 + 30            = 130
    """
    got = [eoq(1200, 100, 6), safety_stock(10, 0.95, 4), reorder_point(50, 2, 30)]
    if not np.allclose(got, [200, 32.897, 130], atol=1e-3):
        raise ValueError(f"inventory formulas are wrong: {got}")


def main():
    check_formulas()

    # ── 7.1 Lấy dự báo tháng tới và sai số các tháng đã qua ────────────────────────────
    predictions = pd.read_csv(PROCESSED / "model_predictions.csv")
    month = predictions.ym.max()                                # tháng tương lai (2023-01)
    past = predictions[predictions.units_sold.notna()]          # các tháng đã có số bán thật, để đo sai số
    plan = predictions[predictions.ym == month][["product_id", "ym", MODEL]].rename(columns={MODEL: "forecast"})

    # ── 7.2 Ghép thêm tồn kho, giá vốn, nhu cầu 12 tháng và tên sản phẩm ──────────────
    panel = pd.read_csv(PROCESSED / "panel.csv", usecols=["product_id", "ym", "stock_on_hand", "cogs"])
    features = pd.read_csv(PROCESSED / "features.csv", usecols=["product_id", "ym", "rolling_mean_12"])
    products = pd.read_csv(PRODUCTS, usecols=["product_id", "product_name", "size", "color"])
    plan = (plan.merge(panel, on=["product_id", "ym"], validate="one_to_one")       # tồn đầu tháng, giá vốn
                .merge(features, on=["product_id", "ym"], validate="one_to_one")    # trung bình bán 12 tháng
                .merge(products, on="product_id", validate="one_to_one"))           # tên, size, màu

    # ── 7.3 Safety stock và ROP ────────────────────────────────────────────────────────
    # shortcut: chỉ có dự báo 1 tháng nên nhân thẳng với lead time; lead time trên 1 tháng thì cần dự báo xa hơn
    lead_time = CONFIG["lead_time_months"]
    sigma = forecast_sigma(past.units_sold, past[MODEL], plan.forecast)
    safety = safety_stock(sigma, CONFIG["service_level"], lead_time)
    plan["safety_stock"] = np.ceil(safety)                      # làm tròn LÊN: thà dư 1 cái còn hơn thiếu
    plan["rop"] = np.ceil(reorder_point(plan.forecast, lead_time, safety))

    # ── 7.4 EOQ ────────────────────────────────────────────────────────────────────────
    # EOQ dùng nhu cầu cả năm: trung bình 12 tháng qua, vì tháng dự báo có thể là mùa thấp điểm
    annual_demand = plan.rolling_mean_12 * 12
    annual_holding_cost = CONFIG["holding_cost_rate"] * plan.cogs   # giữ 1 sản phẩm 1 năm tốn 25% giá vốn
    plan["eoq"] = np.ceil(eoq(annual_demand, CONFIG["ordering_cost"], annual_holding_cost))

    # ── 7.5 Quyết định đặt hàng ────────────────────────────────────────────────────────
    plan["order_now"] = plan.stock_on_hand <= plan.rop
    # Tồn thấp hơn ROP quá nhiều thì một EOQ có thể chưa đủ kéo tồn lên lại ROP
    # → đặt số lớn hơn giữa EOQ và (ROP − tồn). SKU không cần đặt thì order_qty = 0.
    plan["order_qty"] = np.maximum(plan.eoq, plan.rop - plan.stock_on_hand).where(plan.order_now, 0)

    # ── 7.6 Kiểm tra rồi ghi file ──────────────────────────────────────────────────────
    counts = ["stock_on_hand", "safety_stock", "rop", "eoq", "order_qty"]
    # Không được thiếu số liệu, và mọi SKU có dự báo đều phải có trong kế hoạch
    if plan[counts + ["forecast"]].isna().any().any() or len(plan) != (predictions.ym == month).sum():
        raise ValueError("inventory plan has missing SKUs or values")
    plan[counts] = plan[counts].astype(int)                     # số sản phẩm là số nguyên
    plan["forecast"] = plan.forecast.round(1)
    plan = plan[["product_id", "product_name", "size", "color", "forecast", *counts[:4], "order_now", "order_qty"]]
    plan.sort_values("forecast", ascending=False).to_csv(OUT, index=False)

    print(f"{month}: {len(plan):,} SKUs, {plan.order_now.sum():,} need an order now, {plan.order_qty.sum():,} units in total")
    print(plan.nlargest(5, "forecast").to_string(index=False))
    print(f"\nSaved {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
