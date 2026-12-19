"""Sức khỏe tồn kho: kiểm tra stockout_flag và đo hàng tồn thừa (overstock) cho tháng cần dự báo.

Chạy: python scr/inventory/stock_health.py   (sau scr/forecasting/models_prediction.py)
Đọc:  raw_data/Data/inventory.csv, products.csv; processed_data/panel.csv, features.csv, model_predictions.csv
Ghi:  processed_data/stock_health.csv (mỗi SKU một dòng)

Hai câu hỏi:
1. Hết hàng có làm units_sold thấp hơn nhu cầu thật không? Nếu không thì dùng units_sold làm nhu cầu được.
2. Bao nhiêu hàng đang tồn thừa, tương đương bao nhiêu tiền vốn (giá vốn cogs), nằm ở category nào?
"""
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG = yaml.safe_load((ROOT / "config" / "config.yaml").read_text(encoding="utf-8"))
RAW = ROOT / "raw_data" / "Data"
PROCESSED = ROOT / "processed_data"
OUT = PROCESSED / "stock_health.csv"
MODEL = "xgboost"

COVER_MONTHS = 3    # tồn đủ bán quá 3 tháng (90 ngày) là thừa, cùng ngưỡng với overstock_flag trong inventory.csv
LONG_STOCKOUT = 3   # hết hàng từ bấy nhiêu ngày trong tháng thì mới đáng lo bán thiếu so với nhu cầu
OUTPUT_COLUMNS = ["product_id", "category", "status", "stock_on_hand", "forecast", "months_of_cover",
                  "excess_units", "cogs", "stock_value", "excess_value"]


# ---------- Câu hỏi 1: hết hàng ----------

def check_stockout(inv):
    """In ra hết hàng kéo dài bao lâu và tháng có hết hàng có bán ít hơn không."""
    days = inv.stockout_days
    no_stockout = days == 0
    short = days.between(1, LONG_STOCKOUT - 1)
    long = days >= LONG_STOCKOUT

    print("Hết hàng trong tháng:")
    print(f"  0 ngày: {no_stockout.mean():.1%} | 1-2 ngày: {short.mean():.1%}"
          f" | từ {LONG_STOCKOUT} ngày: {long.mean():.1%} số dòng")
    print(f"  Tháng có hết hàng vẫn còn tồn cuối tháng: {(inv.stock_on_hand[days > 0] > 0).mean():.1%}")

    # So cùng SKU: tháng có hết hàng bán bằng bao nhiêu lần trung bình của chính SKU đó
    sku_average = inv.groupby("product_id").units_sold.transform("mean")
    ratio = inv.units_sold / sku_average
    print("  Lượng bán so với trung bình của chính SKU (1.0 = bình thường):")
    for label, rows in {"không hết hàng": no_stockout, "1-2 ngày": short, f"từ {LONG_STOCKOUT} ngày": long}.items():
        print(f"    {label:>14}: {ratio[rows].mean():.2f}")


# ---------- Câu hỏi 2: hàng thừa ----------

def classify(stock, monthly_sales, eligible):
    """dead: không bán được gì trong active_window_months tháng; excess: tồn đủ bán quá COVER_MONTHS tháng; ok: còn lại.

    Trả về (nhóm, số tháng tồn đủ bán, số đơn vị thừa).
    """
    cover = stock / monthly_sales.where(monthly_sales > 0)   # bán bằng 0 thì để trống, tránh chia cho 0
    is_dead = ~eligible
    is_excess = cover > COVER_MONTHS
    # np.select xét điều kiện theo thứ tự, gặp điều kiện đúng đầu tiên thì lấy giá trị tương ứng
    status = np.select([is_dead, is_excess], ["dead", "excess"], "ok")
    excess = np.select([is_dead, is_excess], [stock, stock - COVER_MONTHS * monthly_sales], 0)
    return status, cover, excess


def check_classify():
    """Ví dụ tính tay: tồn 100 với mức bán 10/tháng là thừa 70; tồn 20 là ok; SKU không còn bán thì thừa hết."""
    status, cover, excess = classify(pd.Series([100, 20, 50]), pd.Series([10.0, 10.0, np.nan]),
                                     pd.Series([True, True, False]))
    if list(status) != ["excess", "ok", "dead"] or list(excess) != [70, 0, 50] or cover[0] != 10:
        raise ValueError(f"classify is wrong: {status}, {excess}")


def load_latest_stock():
    """Tồn kho mới nhất của mọi SKU (kể cả SKU không còn bán), kèm dự báo và bán TB 12 tháng."""
    panel = pd.read_csv(PROCESSED / "panel.csv", usecols=["product_id", "ym", "stock_on_hand", "eligible", "category", "cogs"])
    month = panel.ym.max()
    predictions = pd.read_csv(PROCESSED / "model_predictions.csv")[["product_id", "ym", MODEL]]
    predictions = predictions.rename(columns={MODEL: "forecast"})
    # how="left": giữ cả SKU không còn bán, cột forecast của chúng để trống
    sku = panel[panel.ym == month].merge(predictions, on=["product_id", "ym"], how="left", validate="one_to_one")
    if sku.forecast[sku.eligible].isna().any():
        raise ValueError("eligible SKU without forecast: rerun models_prediction.py")

    # Dùng trung bình 12 tháng qua, vì tháng dự báo có thể là mùa thấp điểm và làm phóng đại hàng thừa
    features = pd.read_csv(PROCESSED / "features.csv", usecols=["product_id", "ym", "rolling_mean_12"])
    sku = sku.merge(features, on=["product_id", "ym"], validate="one_to_one")
    return sku, month


def print_summary(sku, month):
    """In tổng hợp theo nhóm dead/excess/ok và theo category."""
    total_value = sku.stock_value.sum()
    print(f"\nTồn kho đầu {month}: {len(sku):,} SKU, {sku.stock_on_hand.sum():,.0f} đơn vị, giá vốn {total_value:,.0f}")

    by_status = sku.groupby("status").agg(skus=("product_id", "size"), units=("stock_on_hand", "sum"),
                                          stock_value=("stock_value", "sum"), excess_value=("excess_value", "sum"))
    by_status["share_of_value"] = by_status.stock_value / total_value
    print(by_status.to_string(formatters={"share_of_value": "{:.1%}".format}, float_format="{:,.0f}".format))

    by_cat = sku.groupby("category").agg(skus=("product_id", "size"), dead_skus=("status", lambda s: (s == "dead").sum()),
                                         stock_value=("stock_value", "sum"), excess_value=("excess_value", "sum"))
    by_cat["excess_share"] = by_cat.excess_value / by_cat.stock_value
    by_cat = by_cat.sort_values("excess_value", ascending=False)
    print("\nTheo category:\n" + by_cat.to_string(formatters={"excess_share": "{:.1%}".format}, float_format="{:,.0f}".format))

    excess_total = sku.excess_value.sum()
    print(f"\nTổng giá vốn bị chôn trong hàng thừa: {excess_total:,.0f} ({excess_total / total_value:.1%} giá trị tồn)")


def main():
    check_classify()

    # Câu hỏi 1
    inv = pd.read_csv(RAW / "inventory.csv", usecols=["product_id", "stock_on_hand", "units_sold", "stockout_days"])
    check_stockout(inv)

    # Câu hỏi 2
    sku, month = load_latest_stock()
    sku["status"], sku["months_of_cover"], sku["excess_units"] = classify(sku.stock_on_hand, sku.rolling_mean_12, sku.eligible)
    sku["stock_value"] = sku.stock_on_hand * sku.cogs     # vốn trong toàn bộ tồn kho
    sku["excess_value"] = sku.excess_units * sku.cogs     # vốn trong phần thừa
    print_summary(sku, month)

    result = sku[OUTPUT_COLUMNS].round({"forecast": 1, "months_of_cover": 1, "excess_units": 0})
    result.sort_values("excess_value", ascending=False).to_csv(OUT, index=False)   # SKU kẹt vốn nhiều nhất lên đầu
    print(f"\nSaved {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
