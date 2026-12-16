"""Dựng panel (product_id, tháng) từ dữ liệu thô.

Chạy: python scr/data/build_panel.py
Đọc:  raw_data/Data/inventory.csv, products.csv
Ghi:  processed_data/panel.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG = yaml.safe_load((ROOT / "config" / "config.yaml").read_text(encoding="utf-8"))
RAW = ROOT / "raw_data" / "Data"
OUT = ROOT / "processed_data" / "panel.csv"

ACTIVE_WINDOW = CONFIG["data"]["active_window_months"]   # SKU được dự báo nếu đã bán trong bấy nhiêu tháng trước (EDA: p95 khoảng khuyết = 12)


def build_panel(inv, prod):
    """Mỗi SKU có đủ mọi tháng, từ tháng đầu tiên đến tháng ngay sau tháng cuối của dữ liệu.

    Tháng không có dòng inventory: bán = nhập = 0, tồn giữ nguyên.
    Tháng cuối panel là tháng cần dự báo: bán và nhập để NaN, tồn là số cuối kỳ gần nhất.
    """
    inv = inv[["product_id", "snapshot_date", "stock_on_hand", "units_received", "units_sold"]].copy()
    inv["ym"] = pd.PeriodIndex(inv.pop("snapshot_date"), freq="M")
    forecast_month = inv.ym.max() + 1

    first = inv.groupby("product_id").ym.min()
    panel = pd.concat([pd.DataFrame({"product_id": pid, "ym": pd.period_range(start, forecast_month, freq="M")})
                       for pid, start in first.items()], ignore_index=True)
    panel = panel.merge(inv, on=["product_id", "ym"], how="left", validate="one_to_one")

    flows = ["units_sold", "units_received"]
    panel["observed"] = panel.units_sold.notna()
    panel[flows] = panel[flows].fillna(0)
    panel.loc[panel.ym == forecast_month, flows] = np.nan
    panel["stock_on_hand"] = panel.groupby("product_id").stock_on_hand.ffill()

    attrs = ["product_id", "category", "segment", "size", "color", "price", "cogs"]
    panel = panel.merge(prod[attrs], on="product_id", how="left", validate="many_to_one")
    panel = panel.sort_values(["product_id", "ym"]).reset_index(drop=True)

    # Chỉ dùng quá khứ: lần bán gần nhất tính đến hết tháng trước
    month_no = panel.ym.dt.year * 12 + panel.ym.dt.month
    last_sale = month_no.where(panel.units_sold > 0).groupby(panel.product_id).transform(lambda s: s.ffill().shift(1))
    panel["months_since_sale"] = month_no - last_sale
    panel["eligible"] = panel.months_since_sale <= ACTIVE_WINDOW
    return panel


def check_panel(panel, inv):
    """Dừng lại nếu panel làm mất số liệu hoặc sai cân bằng tồn kho."""
    def require(ok, message):
        if not ok:
            raise ValueError(message)

    require(panel.units_sold.sum() == inv.units_sold.sum(), "units_sold total differs from inventory.csv")
    require(panel.observed.sum() == len(inv), "inventory rows lost")
    require(panel.category.notna().all(), "product_id missing from products.csv")

    past = panel[panel.units_sold.notna()]
    previous = past.groupby("product_id").stock_on_hand.shift(1)
    gap = (previous + past.units_received - past.units_sold - past.stock_on_hand)[previous.notna()]
    require((gap == 0).all(), f"stock balance broken on {(gap != 0).sum()} rows")


def main():
    inv = pd.read_csv(RAW / "inventory.csv")
    panel = build_panel(inv, pd.read_csv(RAW / "products.csv"))
    check_panel(panel, inv)
    OUT.parent.mkdir(exist_ok=True)
    panel.to_csv(OUT, index=False)
    print(f"{OUT.relative_to(ROOT)}: {len(panel):,} rows, {panel.product_id.nunique():,} SKUs, "
          f"{panel.ym.min()} to {panel.ym.max()}, {panel.eligible.sum():,} eligible")


if __name__ == "__main__":
    main()
