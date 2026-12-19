"""Tạo 28 biến đặc trưng cho mô hình dự báo units_sold.

Chạy: python scr/features/build_features.py   (sau scr/data/build_panel.py)
Đọc:  processed_data/panel.csv
Ghi:  processed_data/features.csv = product_id, ym, eligible, units_sold (mục tiêu) + 28 đặc trưng

28 đặc trưng chia 5 nhóm, mỗi nhóm một hàm add_...:
  1. Lượng bán quá khứ của chính SKU (12)   3. Thông tin sản phẩm (6)        5. Nhóm SKU (2)
  2. Thời gian và tuổi SKU (5)              4. Nhu cầu chung của category (3)
"""
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG = yaml.safe_load((ROOT / "config" / "config.yaml").read_text(encoding="utf-8"))
PANEL = ROOT / "processed_data" / "panel.csv"
OUT = ROOT / "processed_data" / "features.csv"

# Nhóm ABC/ADI chỉ dùng dữ liệu trước mốc này, để validation và test không rò rỉ
VAL_START = pd.Period(f"{CONFIG['split']['validation_year']}-01", "M")
BREAK = pd.Period(CONFIG["data"]["structural_break"], "M")   # gãy cấu trúc từ EDA
KEYS = ["product_id", "ym", "eligible", "units_sold"]        # 4 cột nhận dạng, không phải đặc trưng


def demand_class(x):
    """Phân loại nhu cầu theo ADI (bán thưa hay đều) và CV² (lượng bán ổn định hay không)."""
    sold_months = x[x > 0]
    if len(sold_months) < 2:
        return "few_data"
    adi = len(x) / len(sold_months)                             # cứ bao nhiêu tháng thì bán 1 lần
    cv2 = (sold_months.std() / sold_months.mean()) ** 2         # lượng bán lên xuống mạnh cỡ nào
    # 1.32 và 0.49 là hai ngưỡng chuẩn của phương pháp Syntetos–Boylan
    if adi < 1.32:
        return "smooth" if cv2 < .49 else "erratic"
    return "intermittent" if cv2 < .49 else "lumpy"


def rolling_by_sku(values, product_id, window, stat, min_periods=1):
    """Thống kê `stat` trên cửa sổ `window` tháng, tính riêng cho từng SKU."""
    rolled = values.groupby(product_id).rolling(window, min_periods=min_periods).agg(stat)
    return rolled.reset_index(level=0, drop=True)   # bỏ cấp product_id mà groupby thêm vào, để khớp lại index gốc


def add_sales_history(F, panel):
    """Nhóm 1: lượng bán quá khứ của chính SKU."""
    pid = panel.product_id
    sold = panel.groupby("product_id").units_sold
    past = sold.shift(1)   # dòng tháng m nhận lượng bán tháng m-1: không bao giờ thấy chính tháng đang dự báo

    for k in [1, 2, 3, 6, 12]:
        F[f"lag_{k}"] = sold.shift(k)                        # bán k tháng trước
    for w in [3, 6, 12]:
        F[f"rolling_mean_{w}"] = rolling_by_sku(past, pid, w, "mean")
    F["rolling_std_6"] = rolling_by_sku(past, pid, 6, "std", min_periods=2)
    # Trung bình có trọng số: tháng gần nhất nặng 30%, càng xa càng nhẹ
    F["ewm_03"] = past.groupby(pid).transform(lambda x: x.ewm(alpha=.3).mean())
    no_sale = (past == 0).astype(float).where(past.notna())  # 1 = tháng không bán, 0 = có bán, trống = chưa có dữ liệu
    F["zero_share_6"] = rolling_by_sku(no_sale, pid, 6, "mean")
    F["months_since_sale"] = panel.months_since_sale         # đã tính trong build_panel
    return F


def add_time(F, panel):
    """Nhóm 2: thời gian và tuổi SKU."""
    F["month"] = panel.ym.dt.month                           # mùa vụ
    F["year"] = panel.ym.dt.year                             # xu hướng dài hạn
    F["post_2019"] = (panel.ym >= BREAK).astype(int)         # 1 từ khi sức bán giảm mạnh
    F["age_months"] = panel.groupby("product_id").cumcount() # đếm 0, 1, 2... = số tháng SKU đã có mặt
    F["is_new"] = (F.age_months < 6).astype(int)
    return F


def add_product(F, panel):
    """Nhóm 3: thông tin sản phẩm."""
    F["price"] = panel.price
    F["margin"] = (panel.price - panel.cogs) / panel.price
    for column in ["category", "segment", "size", "color"]:
        F[column] = panel[column]
    return F


def add_category_demand(F, panel):
    """Nhóm 4: lượng bán trung bình trên mỗi SKU đủ điều kiện của cả category."""
    # Bảng tháng x category, mỗi ô là lượng bán trung bình của một SKU
    cat = panel[panel.eligible].groupby(["ym", "category"]).units_sold.mean().unstack()
    # Đủ mọi tháng đến tháng dự báo, để shift theo lịch không bị lệch khi thiếu tháng
    all_months = pd.period_range(cat.index.min(), panel.ym.max(), freq="M", name="ym")
    cat = cat.reindex(all_months)

    tables = {
        "cat_lag_1": cat.shift(1),                                    # tháng trước
        "cat_lag_12": cat.shift(12),                                  # cùng tháng năm trước
        "cat_rm_3": cat.shift(1).rolling(3, min_periods=1).mean(),    # trung bình 3 tháng trước
    }
    for name, table in tables.items():
        long = table.stack().rename(name).reset_index()   # dạng dài: ym, category, giá trị
        F = F.merge(long, on=["ym", "category"], how="left", validate="many_to_one")
    return F


def add_sku_groups(F, panel):
    """Nhóm 5: nhóm ABC và kiểu nhu cầu, chỉ tính từ dữ liệu trước VAL_START."""
    started = panel.months_since_sale.notna() | (panel.units_sold > 0)   # bỏ các tháng trước lần bán đầu tiên
    hist = panel[(panel.ym < VAL_START) & started]
    by_sku = hist.groupby("product_id").units_sold

    # ABC: xếp SKU theo tổng bán; nhóm làm ra 80% lượng bán là A, 15% tiếp là B, 5% cuối là C
    total = by_sku.sum().sort_values(ascending=False)
    cumulative_share = total.cumsum() / total.sum()
    abc = pd.cut(cumulative_share, [-1, .8, .95, 1.01], labels=list("ABC")).astype(str)

    # SKU chưa có lịch sử trước VAL_START thì là "new"
    F["adi_class"] = panel.product_id.map(by_sku.apply(demand_class)).fillna("new")
    F["abc"] = panel.product_id.map(abc).fillna("new")
    return F


def build_features(panel):
    """Mọi đặc trưng tính từ lượng bán đều dịch ít nhất 1 tháng: dòng tháng m chỉ dùng dữ liệu trước m.

    panel phải xếp theo product_id, ym và không khuyết tháng (đúng như build_panel tạo ra).
    """
    F = panel[KEYS].copy()
    F = add_sales_history(F, panel)
    F = add_time(F, panel)
    F = add_product(F, panel)
    F = add_category_demand(F, panel)
    F = add_sku_groups(F, panel)
    return F


def check_no_leakage(panel, features):
    """Đổi lượng bán từ VAL_START trở đi: đặc trưng đến hết VAL_START không được thay đổi."""
    changed = panel.copy()
    changed.loc[changed.ym >= VAL_START, "units_sold"] += 1000   # cố tình sửa "tương lai" thật lớn
    rows = panel.ym <= VAL_START
    columns = features.columns.drop("units_sold")
    if not build_features(changed).loc[rows, columns].equals(features.loc[rows, columns]):
        raise ValueError("leakage: features depend on current or future units_sold")


def main():
    panel = pd.read_csv(PANEL)
    panel["ym"] = pd.PeriodIndex(panel.ym, freq="M")   # CSV lưu tháng dạng chữ, đổi lại thành kiểu tháng
    features = build_features(panel)
    check_no_leakage(panel, features)                  # rò rỉ thì dừng, không ghi file
    features.to_csv(OUT, index=False)
    print(f"{OUT.relative_to(ROOT)}: {len(features):,} rows, {features.shape[1] - len(KEYS)} features")


if __name__ == "__main__":
    main()
