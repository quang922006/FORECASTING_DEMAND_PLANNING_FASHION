"""Dựng panel (product_id, tháng) từ dữ liệu thô.

Chạy: python scr/data/build_panel.py
Đọc:  raw_data/Data/inventory.csv, products.csv
Ghi:  processed_data/panel.csv

Panel = bảng mà mỗi SKU có đủ mọi tháng, từ tháng đầu tiên xuất hiện đến tháng cần dự báo.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

# File này nằm ở scr/data/, đi lên 2 cấp là thư mục gốc dự án
ROOT = Path(__file__).resolve().parents[2]
CONFIG = yaml.safe_load((ROOT / "config" / "config.yaml").read_text(encoding="utf-8"))
RAW = ROOT / "raw_data" / "Data"
OUT = ROOT / "processed_data" / "panel.csv"

ACTIVE_WINDOW = CONFIG["data"]["active_window_months"]   # SKU được dự báo nếu đã bán trong bấy nhiêu tháng trước (EDA: p95 khoảng khuyết = 12)
INVENTORY_COLUMNS = ["product_id", "snapshot_date", "stock_on_hand", "units_received", "units_sold"]
PRODUCT_COLUMNS = ["product_id", "category", "segment", "size", "color", "price", "cogs"]
FLOWS = ["units_sold", "units_received"]   # hai cột "dòng chảy": bán ra và nhập vào


def build_panel(inv, prod):
    """Mỗi SKU có đủ mọi tháng, từ tháng đầu tiên đến tháng ngay sau tháng cuối của dữ liệu.

    Tháng không có dòng inventory: bán = nhập = 0, tồn giữ nguyên.
    Tháng cuối panel là tháng cần dự báo: bán và nhập để NaN, tồn là số cuối kỳ gần nhất.
    """
    # Bước 1: đổi ngày chốt sổ (2022-10-31) thành tháng (2022-10)
    inv = inv[INVENTORY_COLUMNS].copy()
    inv["ym"] = pd.PeriodIndex(inv["snapshot_date"], freq="M")
    inv = inv.drop(columns="snapshot_date")
    forecast_month = inv.ym.max() + 1   # tháng cần dự báo = tháng cuối có dữ liệu + 1

    # Bước 2: tạo khung, mỗi SKU đủ mọi tháng từ tháng đầu tiên đến tháng dự báo
    first_month = inv.groupby("product_id").ym.min()
    frames = []
    for product_id, start in first_month.items():
        months = pd.period_range(start, forecast_month, freq="M")
        frames.append(pd.DataFrame({"product_id": product_id, "ym": months}))
    panel = pd.concat(frames, ignore_index=True)

    # Bước 3: ghép số liệu thật vào khung; tháng không có dòng trong inventory thì để trống
    # validate="one_to_one": báo lỗi nếu một SKU-tháng có 2 dòng trong inventory (dữ liệu trùng)
    panel = panel.merge(inv, on=["product_id", "ym"], how="left", validate="one_to_one")

    # Bước 4: lấp tháng trống
    panel["observed"] = panel.units_sold.notna()            # True = tháng có dòng thật trong inventory.csv
    panel[FLOWS] = panel[FLOWS].fillna(0)                   # không có dòng = không có giao dịch
    panel.loc[panel.ym == forecast_month, FLOWS] = np.nan   # tháng dự báo chưa xảy ra nên để trống
    # Tồn tháng trống = tồn tháng trước của chính SKU đó (ffill: điền tiếp từ trên xuống)
    panel["stock_on_hand"] = panel.groupby("product_id").stock_on_hand.ffill()

    # Bước 5: ghép thông tin sản phẩm, rồi xếp theo SKU và tháng (các bước sau cần đúng thứ tự này)
    panel = panel.merge(prod[PRODUCT_COLUMNS], on="product_id", how="left", validate="many_to_one")
    panel = panel.sort_values(["product_id", "ym"]).reset_index(drop=True)

    # Bước 6: đánh dấu SKU còn bán. Chỉ dùng quá khứ: lần bán gần nhất tính đến hết tháng trước.
    month_no = panel.ym.dt.year * 12 + panel.ym.dt.month    # đếm tháng liên tục để trừ ra số tháng chênh lệch
    sale_month = month_no.where(panel.units_sold > 0)       # chỉ giữ số tháng ở các tháng có bán
    # ffill: mang "tháng có bán gần nhất" xuống các dòng sau; shift(1): lùi 1 dòng để bỏ tháng hiện tại
    last_sale = sale_month.groupby(panel.product_id).transform(lambda s: s.ffill().shift(1))
    panel["months_since_sale"] = month_no - last_sale
    panel["eligible"] = panel.months_since_sale <= ACTIVE_WINDOW   # True = được đem đi dự báo
    return panel


def check_panel(panel, inv):
    """Dừng lại nếu panel làm mất số liệu hoặc sai cân bằng tồn kho."""
    def require(ok, message):
        if not ok:
            raise ValueError(message)

    require(panel.units_sold.sum() == inv.units_sold.sum(), "units_sold total differs from inventory.csv")
    require(panel.observed.sum() == len(inv), "inventory rows lost")
    require(panel.category.notna().all(), "product_id missing from products.csv")

    # Cân bằng kho trên các tháng đã xảy ra: tồn tháng trước + nhập - bán = tồn tháng này
    past = panel[panel.units_sold.notna()]
    previous_stock = past.groupby("product_id").stock_on_hand.shift(1)
    gap = previous_stock + past.units_received - past.units_sold - past.stock_on_hand
    gap = gap[previous_stock.notna()]   # tháng đầu của mỗi SKU không có tháng trước để so
    require((gap == 0).all(), f"stock balance broken on {(gap != 0).sum()} rows")


def main():
    inv = pd.read_csv(RAW / "inventory.csv")
    prod = pd.read_csv(RAW / "products.csv")
    panel = build_panel(inv, prod)
    check_panel(panel, inv)   # sai thì dừng ở đây, không ghi file

    OUT.parent.mkdir(exist_ok=True)
    panel.to_csv(OUT, index=False)
    print(f"{OUT.relative_to(ROOT)}: {len(panel):,} rows, {panel.product_id.nunique():,} SKUs, "
          f"{panel.ym.min()} to {panel.ym.max()}, {panel.eligible.sum():,} eligible")


if __name__ == "__main__":
    main()
