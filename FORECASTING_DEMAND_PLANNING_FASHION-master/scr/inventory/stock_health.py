"""Sức khỏe tồn kho: kiểm tra stockout_flag và đo hàng tồn thừa (overstock) cho tháng cần dự báo.

Chạy: python scr/inventory/stock_health.py   (sau scr/forecasting/train.py)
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


def check_stockout(inv):
    """In ra hết hàng kéo dài bao lâu và tháng có hết hàng có bán ít hơn không."""
    days = inv.stockout_days
    print("Hết hàng trong tháng:")
    print(f"  0 ngày: {(days == 0).mean():.1%} | 1-2 ngày: {days.between(1, LONG_STOCKOUT - 1).mean():.1%}"
          f" | từ {LONG_STOCKOUT} ngày: {(days >= LONG_STOCKOUT).mean():.1%} số dòng")
    print(f"  Tháng có hết hàng vẫn còn tồn cuối tháng: {(inv.stock_on_hand[days > 0] > 0).mean():.1%}")
    # So cùng SKU: tháng có hết hàng bán bằng bao nhiêu lần trung bình của chính SKU đó
    ratio = inv.units_sold / inv.groupby("product_id").units_sold.transform("mean")
    print("  Lượng bán so với trung bình của chính SKU (1.0 = bình thường):")
    for label, rows in {"không hết hàng": days == 0, "1-2 ngày": days.between(1, LONG_STOCKOUT - 1),
                        f"từ {LONG_STOCKOUT} ngày": days >= LONG_STOCKOUT}.items():
        print(f"    {label:>14}: {ratio[rows].mean():.2f}")


def classify(stock, monthly_sales, eligible):
    """dead: không bán được gì trong active_window_months tháng; excess: tồn đủ bán quá COVER_MONTHS tháng; ok: còn lại.

    Trả về (nhóm, số tháng tồn đủ bán, số đơn vị thừa).
    """
    cover = stock / monthly_sales.where(monthly_sales > 0)
    status = np.select([~eligible, cover > COVER_MONTHS], ["dead", "excess"], "ok")
    excess = np.select([~eligible, cover > COVER_MONTHS], [stock, stock - COVER_MONTHS * monthly_sales], 0)
    return status, cover, excess


def check_classify():
    """Ví dụ tính tay: tồn 100 với mức bán 10/tháng là thừa 70; tồn 20 là ok; SKU không còn bán thì thừa hết."""
    status, cover, excess = classify(pd.Series([100, 20, 50]), pd.Series([10.0, 10.0, np.nan]),
                                     pd.Series([True, True, False]))
    if list(status) != ["excess", "ok", "dead"] or list(excess) != [70, 0, 50] or cover[0] != 10:
        raise ValueError(f"classify is wrong: {status}, {excess}")


def main():
    check_classify()
    inv = pd.read_csv(RAW / "inventory.csv", usecols=["product_id", "stock_on_hand", "units_sold", "stockout_days"])
    check_stockout(inv)

    panel = pd.read_csv(PROCESSED / "panel.csv", usecols=["product_id", "ym", "stock_on_hand", "eligible", "category", "cogs"])
    month = panel.ym.max()
    sku = panel[panel.ym == month].merge(
        pd.read_csv(PROCESSED / "model_predictions.csv")[["product_id", "ym", MODEL]].rename(columns={MODEL: "forecast"}),
        on=["product_id", "ym"], how="left", validate="one_to_one")
    if sku.forecast[sku.eligible].isna().any():
        raise ValueError("eligible SKU without forecast: rerun train.py")

    # Dùng trung bình 12 tháng qua, vì tháng dự báo có thể là mùa thấp điểm và làm phóng đại hàng thừa
    sku = sku.merge(pd.read_csv(PROCESSED / "features.csv", usecols=["product_id", "ym", "rolling_mean_12"]),
                    on=["product_id", "ym"], validate="one_to_one")
    sku["status"], sku["months_of_cover"], sku["excess_units"] = classify(sku.stock_on_hand, sku.rolling_mean_12, sku.eligible)
    sku["stock_value"] = sku.stock_on_hand * sku.cogs
    sku["excess_value"] = sku.excess_units * sku.cogs

    total_value = sku.stock_value.sum()
    print(f"\nTồn kho đầu {month}: {len(sku):,} SKU, {sku.stock_on_hand.sum():,.0f} đơn vị, giá vốn {total_value:,.0f}")
    by_status = sku.groupby("status").agg(skus=("product_id", "size"), units=("stock_on_hand", "sum"),
                                          stock_value=("stock_value", "sum"), excess_value=("excess_value", "sum"))
    by_status["share_of_value"] = by_status.stock_value / total_value
    print(by_status.to_string(formatters={"share_of_value": "{:.1%}".format}, float_format="{:,.0f}".format))

    by_cat = sku.groupby("category").agg(skus=("product_id", "size"), dead_skus=("status", lambda s: (s == "dead").sum()),
                                         stock_value=("stock_value", "sum"), excess_value=("excess_value", "sum"))
    by_cat["excess_share"] = by_cat.excess_value / by_cat.stock_value
    print("\nTheo category:\n" + by_cat.sort_values("excess_value", ascending=False).to_string(
        formatters={"excess_share": "{:.1%}".format}, float_format="{:,.0f}".format))
    print(f"\nTổng giá vốn bị chôn trong hàng thừa: {sku.excess_value.sum():,.0f} ({sku.excess_value.sum() / total_value:.1%} giá trị tồn)")

    cols = ["product_id", "category", "status", "stock_on_hand", "forecast", "months_of_cover",
            "excess_units", "cogs", "stock_value", "excess_value"]
    sku[cols].round({"forecast": 1, "months_of_cover": 1, "excess_units": 0}).sort_values(
        "excess_value", ascending=False).to_csv(OUT, index=False)
    print(f"\nSaved {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
