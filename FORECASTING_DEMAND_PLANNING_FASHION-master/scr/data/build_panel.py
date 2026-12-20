"""BƯỚC 1: Dựng panel (product_id × tháng) từ dữ liệu thô.

Chạy: python scr/data/build_panel.py
Đọc:  raw_data/Data/inventory.csv, products.csv
Ghi:  processed_data/panel.csv

PANEL LÀ GÌ, VÌ SAO CẦN?
    inventory.csv chỉ có dòng ở những tháng SKU có bán. Tháng không bán thì không có dòng nào.
    Mô hình lại cần chuỗi tháng LIÊN TỤC để tính lag_1 (tháng trước), lag_12 (cùng tháng năm trước)...
    Nếu thiếu tháng, "dòng phía trên" chưa chắc là "tháng trước", lag sẽ sai.
    Vì vậy ta lấp các tháng trống, để mỗi SKU có đủ mọi tháng.

    Ví dụ SKU 7, dữ liệu kết thúc ở 2022-12:

        inventory.csv                 panel.csv
        2022-08  bán 3                2022-08  bán 3    observed=True
        (không có 2022-09)     ──►    2022-09  bán 0    observed=False   ← tháng thêm vào
        2022-10  bán 2                2022-10  bán 2    observed=True
        2022-11  bán 4                2022-11  bán 4    observed=True
        2022-12  bán 1                2022-12  bán 1    observed=True
                                      2023-01  bán NaN                   ← tháng cần dự báo

CÁC CỘT TRONG panel.csv
    product_id, ym          : SKU và tháng (mỗi cặp đúng 1 dòng)
    stock_on_hand           : tồn cuối tháng
    units_received          : nhập trong tháng
    units_sold              : bán trong tháng (BIẾN MỤC TIÊU cần dự báo)
    observed                : True = có dòng thật trong inventory.csv, False = tháng do ta lấp vào
    category ... cogs       : thuộc tính sản phẩm, lấy từ products.csv
    months_since_sale       : đã bao nhiêu tháng kể từ lần bán gần nhất (chỉ nhìn quá khứ)
    eligible                : True = SKU còn "sống", sẽ được đem đi dự báo ở tháng đó
"""
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

# ── Đường dẫn và cấu hình ─────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parents[2]            # thư mục gốc dự án (lùi 2 cấp từ scr/data/)
CONFIG = yaml.safe_load((ROOT / "config" / "config.yaml").read_text(encoding="utf-8"))
RAW = ROOT / "raw_data" / "Data"                      # nơi chứa file CSV gốc
OUT = ROOT / "processed_data" / "panel.csv"           # nơi ghi kết quả

# SKU chỉ được dự báo nếu đã bán trong 12 tháng gần nhất (đổi trong config.yaml).
# Lý do chọn 12: EDA cho thấy 95% khoảng ngừng bán dài không quá 12 tháng.
# Ngừng lâu hơn thì coi như SKU đã chết, không cần dự báo.
ACTIVE_WINDOW = CONFIG["data"]["active_window_months"]


def build_panel(inv, prod):
    """Biến inventory.csv (thiếu tháng) thành bảng đủ mọi tháng cho từng SKU.

    inv:  bảng inventory.csv
    prod: bảng products.csv
    Trả về: panel, xếp theo product_id rồi ym
    """

    # ── 1.1 Chỉ giữ các cột cần dùng, đổi ngày thành tháng ─────────────────────────────
    cols = ["product_id", "snapshot_date", "stock_on_hand", "units_received", "units_sold"]
    inv = inv[cols].copy()                                  # .copy() để không sửa bảng gốc
    inv["ym"] = pd.PeriodIndex(inv["snapshot_date"], freq="M")   # "2022-10-31" → tháng 2022-10
    inv = inv.drop(columns="snapshot_date")                 # có ym rồi, bỏ cột ngày

    # Tháng cần dự báo = tháng ngay sau tháng cuối cùng có dữ liệu.
    # Dữ liệu kết thúc 2022-12 → dự báo 2023-01.
    forecast_month = inv["ym"].max() + 1

    # ── 1.2 Tạo khung: mỗi SKU có đủ mọi tháng, từ tháng đầu tiên đến forecast_month ───
    first_month = inv.groupby("product_id")["ym"].min()     # tháng đầu tiên mỗi SKU xuất hiện

    frames = []
    for product_id, start in first_month.items():
        months = pd.period_range(start, forecast_month, freq="M")   # vd: 2022-10, 2022-11, 2022-12, 2023-01
        frames.append(pd.DataFrame({"product_id": product_id, "ym": months}))
    panel = pd.concat(frames, ignore_index=True)            # ghép khung của mọi SKU thành 1 bảng

    # ── 1.3 Đổ số liệu thật vào khung ──────────────────────────────────────────────────
    # how="left": giữ MỌI dòng của khung. Tháng không có trong inventory sẽ có giá trị NaN (ô trống).
    # validate="one_to_one": báo lỗi nếu một cặp SKU-tháng có 2 dòng trong inventory.
    panel = panel.merge(inv, on=["product_id", "ym"], how="left", validate="one_to_one")

    # ── 1.4 Điền các ô trống ───────────────────────────────────────────────────────────
    # Ghi lại tháng nào có dòng thật TRƯỚC khi điền, vì sau khi điền thì không phân biệt được nữa.
    panel["observed"] = panel["units_sold"].notna()

    flows = ["units_sold", "units_received"]                # "dòng chảy": lượng phát sinh trong tháng
    panel[flows] = panel[flows].fillna(0)                   # không có dòng = tháng đó không bán, không nhập

    # Tháng dự báo thì CHƯA BIẾT bán bao nhiêu. Để NaN, không để 0,
    # nếu không mô hình sẽ hiểu nhầm là "đã biết tháng này bán 0".
    panel.loc[panel["ym"] == forecast_month, flows] = np.nan

    # Tồn kho là "số dư", không phải dòng chảy: không bán, không nhập thì tồn giữ nguyên.
    # ffill = forward fill: điền ô trống bằng giá trị gần nhất phía trên, làm riêng trong từng SKU.
    # Tháng dự báo cũng nhận tồn cuối kỳ gần nhất, tức là tồn đầu tháng cần dự báo.
    panel["stock_on_hand"] = panel.groupby("product_id")["stock_on_hand"].ffill()

    # ── 1.5 Thêm thuộc tính sản phẩm từ products.csv ───────────────────────────────────
    attrs = ["product_id", "category", "segment", "size", "color", "price", "cogs"]
    # validate="many_to_one": nhiều tháng của panel ứng với 1 dòng sản phẩm (báo lỗi nếu products bị trùng)
    panel = panel.merge(prod[attrs], on="product_id", how="left", validate="many_to_one")
    panel = panel.sort_values(["product_id", "ym"]).reset_index(drop=True)

    # ── 1.6 months_since_sale: bao nhiêu tháng kể từ lần bán gần nhất ─────────────────
    # Chỉ nhìn đến hết THÁNG TRƯỚC, không nhìn tháng hiện tại, để không lộ đáp án cho mô hình.
    #
    #   Ví dụ 1 SKU:     ym:   01    02    03    04    05
    #            units_sold:    5     0     0     2     ?
    #     lần bán trước đó:     -    01    01    01    04
    #     months_since_sale:  NaN     1     2     3     1

    # Đánh số tháng liên tục để trừ được cho nhau: 2023-01 → 24277, 2022-12 → 24276, cách nhau 1.
    month_no = panel["ym"].dt.year * 12 + panel["ym"].dt.month

    # Chỉ giữ số tháng ở những tháng có bán, các tháng khác để NaN.
    #   ví dụ trên → [01, NaN, NaN, 04, NaN]
    sale_month = month_no.where(panel["units_sold"] > 0)

    # Làm riêng trong từng SKU:
    #   ffill()  : kéo tháng bán gần nhất xuống các dòng dưới → [01, 01, 01, 04, 04]
    #   shift(1) : lùi xuống 1 dòng, để mỗi dòng chỉ thấy đến tháng trước → [NaN, 01, 01, 01, 04]
    last_sale = sale_month.groupby(panel["product_id"]).transform(lambda s: s.ffill().shift(1))

    panel["months_since_sale"] = month_no - last_sale       # → [NaN, 1, 2, 3, 1]

    # ── 1.7 eligible: SKU-tháng nào được đem đi dự báo ─────────────────────────────────
    # True nếu đã bán trong ACTIVE_WINDOW (12) tháng gần nhất.
    # SKU chưa từng bán (months_since_sale = NaN) thì so sánh ra False, nên không được dự báo.
    panel["eligible"] = panel["months_since_sale"] <= ACTIVE_WINDOW

    return panel


def check_panel(panel, inv):
    """Kiểm tra panel. Sai ở đâu thì dừng chương trình và báo lỗi ngay, không ghi file hỏng."""

    def require(ok, message):
        if not ok:
            raise ValueError(message)

    # Kiểm tra 1: tổng lượng bán phải giữ nguyên. Lấp tháng trống chỉ thêm số 0, không được làm đổi tổng.
    require(panel["units_sold"].sum() == inv["units_sold"].sum(),
            "units_sold total differs from inventory.csv")

    # Kiểm tra 2: mọi dòng của inventory.csv đều phải có mặt trong panel (observed=True).
    require(panel["observed"].sum() == len(inv), "inventory rows lost")

    # Kiểm tra 3: SKU nào cũng tìm được thông tin trong products.csv.
    require(panel["category"].notna().all(), "product_id missing from products.csv")

    # Kiểm tra 4: cân bằng tồn kho ở mọi tháng đã biết:
    #     tồn tháng này = tồn tháng trước + nhập − bán
    # Đúng cả với tháng ta tự lấp: nhập = bán = 0 nên tồn giữ nguyên.
    past = panel[panel["units_sold"].notna()]               # bỏ tháng dự báo (chưa có số bán)
    previous = past.groupby("product_id")["stock_on_hand"].shift(1)   # tồn tháng trước của cùng SKU
    gap = previous + past["units_received"] - past["units_sold"] - past["stock_on_hand"]
    gap = gap[previous.notna()]                             # tháng đầu của SKU không có tháng trước để so
    require((gap == 0).all(), f"stock balance broken on {(gap != 0).sum()} rows")


def main():
    inv = pd.read_csv(RAW / "inventory.csv")                # đọc dữ liệu thô
    prod = pd.read_csv(RAW / "products.csv")

    panel = build_panel(inv, prod)                          # dựng panel
    check_panel(panel, inv)                                 # kiểm tra trước khi ghi

    OUT.parent.mkdir(exist_ok=True)                         # tạo thư mục processed_data nếu chưa có
    panel.to_csv(OUT, index=False)

    print(f"{OUT.relative_to(ROOT)}: {len(panel):,} rows, {panel['product_id'].nunique():,} SKUs, "
          f"{panel['ym'].min()} to {panel['ym'].max()}, {panel['eligible'].sum():,} eligible")


if __name__ == "__main__":
    main()
