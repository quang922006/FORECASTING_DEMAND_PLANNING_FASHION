"""Tạo 28 biến đặc trưng cho mô hình dự báo units_sold.

Chạy: python scr/features/build_features.py   (sau scr/data/build_panel.py)
Đọc:  processed_data/panel.csv
Ghi:  processed_data/features.csv = product_id, ym, eligible, units_sold (mục tiêu) + 28 đặc trưng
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
KEYS = ["product_id", "ym", "eligible", "units_sold"]


def demand_class(x):
    """Phân loại nhu cầu theo ADI (bán thưa hay đều) và CV² (lượng bán ổn định hay không)."""
    nz = x[x > 0]
    if len(nz) < 2:
        return "few_data"
    adi, cv2 = len(x) / len(nz), (nz.std() / nz.mean()) ** 2
    if adi < 1.32:
        return "smooth" if cv2 < .49 else "erratic"
    return "intermittent" if cv2 < .49 else "lumpy"


def build_features(panel):
    """Mọi đặc trưng tính từ lượng bán đều dịch ít nhất 1 tháng: dòng tháng m chỉ dùng dữ liệu trước m.

    panel phải xếp theo product_id, ym và không khuyết tháng (đúng như build_panel tạo ra).
    """
    pid = panel.product_id
    sold = panel.groupby("product_id").units_sold
    past = sold.shift(1)
    past_by_sku = past.groupby(pid)

    def roll(window, stat, min_periods=1):
        return past_by_sku.rolling(window, min_periods=min_periods).agg(stat).reset_index(level=0, drop=True)

    F = panel[KEYS].copy()

    # Lượng bán quá khứ của chính SKU
    for k in [1, 2, 3, 6, 12]:
        F[f"lag_{k}"] = sold.shift(k)
    for w in [3, 6, 12]:
        F[f"rolling_mean_{w}"] = roll(w, "mean")
    F["rolling_std_6"] = roll(6, "std", 2)
    F["ewm_03"] = past_by_sku.transform(lambda x: x.ewm(alpha=.3).mean())
    F["zero_share_6"] = ((past == 0).astype(float).where(past.notna()).groupby(pid)
                         .rolling(6, min_periods=1).mean().reset_index(level=0, drop=True))
    F["months_since_sale"] = panel.months_since_sale

    # Thời gian và tuổi SKU
    F["month"] = panel.ym.dt.month
    F["year"] = panel.ym.dt.year
    F["post_2019"] = (panel.ym >= BREAK).astype(int)
    F["age_months"] = panel.groupby("product_id").cumcount()
    F["is_new"] = (F.age_months < 6).astype(int)

    # Thuộc tính sản phẩm
    F["price"] = panel.price
    F["margin"] = (panel.price - panel.cogs) / panel.price
    for c in ["category", "segment", "size", "color"]:
        F[c] = panel[c]

    # Nhu cầu chung của category: lượng bán trung bình trên mỗi SKU đủ điều kiện
    cat = panel[panel.eligible].groupby(["ym", "category"]).units_sold.mean().unstack()
    cat = cat.reindex(pd.period_range(cat.index.min(), panel.ym.max(), freq="M", name="ym"))
    for name, table in {"cat_lag_1": cat.shift(1), "cat_lag_12": cat.shift(12),
                        "cat_rm_3": cat.shift(1).rolling(3, min_periods=1).mean()}.items():
        F = F.merge(table.stack().rename(name).reset_index(), on=["ym", "category"], how="left", validate="many_to_one")

    # Nhóm SKU
    hist = panel[(panel.ym < VAL_START) & (panel.months_since_sale.notna() | (panel.units_sold > 0))]
    by_sku = hist.groupby("product_id").units_sold
    total = by_sku.sum().sort_values(ascending=False)
    abc = pd.cut(total.cumsum() / total.sum(), [-1, .8, .95, 1.01], labels=list("ABC")).astype(str)
    F["adi_class"] = pid.map(by_sku.apply(demand_class)).fillna("new")
    F["abc"] = pid.map(abc).fillna("new")
    return F


def check_no_leakage(panel, features):
    """Đổi lượng bán từ VAL_START trở đi: đặc trưng đến hết VAL_START không được thay đổi."""
    changed = panel.copy()
    changed.loc[changed.ym >= VAL_START, "units_sold"] += 1000
    upto = panel.ym <= VAL_START
    cols = features.columns.drop("units_sold")
    if not build_features(changed).loc[upto, cols].equals(features.loc[upto, cols]):
        raise ValueError("leakage: features depend on current or future units_sold")


def main():
    panel = pd.read_csv(PANEL)
    panel["ym"] = pd.PeriodIndex(panel.ym, freq="M")
    features = build_features(panel)
    check_no_leakage(panel, features)
    features.to_csv(OUT, index=False)
    print(f"{OUT.relative_to(ROOT)}: {len(features):,} rows, {features.shape[1] - len(KEYS)} features")


if __name__ == "__main__":
    main()
