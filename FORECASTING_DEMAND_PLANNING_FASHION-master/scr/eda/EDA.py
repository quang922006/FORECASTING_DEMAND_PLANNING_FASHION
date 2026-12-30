# %% [markdown]
# # EDA: Vì sao hàng tồn nhiều, và có dự báo được nhu cầu không?
#
# **Bài toán:** Tối ưu quyết định nhập hàng theo từng SKU dựa trên dự báo nhu cầu, nhằm giảm tồn kho dư thừa cho doanh nghiệp thời trang online.
#
# **Notebook này trả lời 3 câu hỏi:**
#
# | Câu hỏi | Xem ở mục |
# |---|---|
# | 1. Dữ liệu có đủ tin cậy để dùng không? | 0, 1, 2 |
# | 2. Doanh nghiệp đang tồn thừa bao nhiêu, vì sao? | 3, 5 |
# | 3. Nhu cầu có quy luật để dự báo không, và thông tin nào giúp dự báo? | 4, 6, 7, 8 |
#
# Mục 9 tổng hợp kết luận. Mỗi mục đều theo thứ tự: **Câu hỏi → code và số liệu → Kết quả → Ý nghĩa cho bài toán**. Đọc nhanh thì chỉ cần đọc phần chữ.
#
# **Từ ngữ hay gặp**
#
# | Từ | Nghĩa |
# |---|---|
# | SKU | Một sản phẩm với size và màu cụ thể, ứng với một `product_id` |
# | `units_sold` | Lượng bán của một SKU trong một tháng. Đây là con số cần dự báo |
# | `units_received` | Lượng nhập trong tháng |
# | `stock_on_hand` | Tồn kho cuối tháng |
# | Hàng thừa | Phần tồn vượt quá lượng đủ bán trong 3 tháng |
# | Hàng chết | SKU không bán được cái nào trong 12 tháng gần nhất |
# | Trung vị | Giá trị đứng giữa: một nửa thấp hơn, một nửa cao hơn |
# | Tương quan | Từ −1 đến 1. Gần 1: cùng tăng cùng giảm. Gần 0: không liên quan |
#
# **Cách chạy:** bấm Run All trong VS Code, hoặc chạy `python scr/eda/EDA.py`. Hình được lưu ở `scr/eda/eda_figures/`.

# %%
import sys
from pathlib import Path

import matplotlib
INTERACTIVE = "ipykernel" in sys.modules
if not INTERACTIVE:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
DATA = HERE.parents[1] / "raw_data" / "Data"
FIG = HERE / "eda_figures"
FIG.mkdir(exist_ok=True)
pd.set_option("display.width", 200, "display.max_columns", 40)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / f"{name}.png", dpi=110)
    plt.show() if INTERACTIVE else plt.close(fig)


def section(t):
    print(f"\n{'=' * 80}\n{t}\n{'=' * 80}")


# %% [markdown]
# ## 0. Có những dữ liệu gì?
#
# **Câu hỏi:** Có những bảng nào, từ khi nào đến khi nào, và các bảng có nối được với nhau không?

# %%
section("0. TỔNG QUAN")
raw = {f.stem: pd.read_csv(f, low_memory=False) for f in sorted(DATA.glob("*.csv"))}
date_cols = {"customers": "signup_date", "inventory": "snapshot_date", "orders": "order_date",
             "promotions": "start_date", "returns": "return_date", "reviews": "review_date",
             "sales": "Date", "shipments": "ship_date", "web_traffic": "date"}
overview = pd.DataFrame([{
    "bảng": k, "số dòng": len(d), "số cột": d.shape[1],
    "từ ngày": d[date_cols[k]].min() if k in date_cols else "",
    "đến ngày": d[date_cols[k]].max() if k in date_cols else "",
} for k, d in raw.items()])
print(overview.to_string(index=False))

inv, prod, orders, oi = raw["inventory"], raw["products"], raw["orders"], raw["order_items"]
ret, rev, promo, web, sales = raw["returns"], raw["reviews"], raw["promotions"], raw["web_traffic"], raw["sales"]

# Kiểm tra khóa: có dòng trùng không, có mã nào không tìm thấy ở bảng gốc không
print("\nKiểm tra nối bảng:")
keys = {
    "Mỗi product_id chỉ có 1 dòng trong products": prod.product_id.is_unique,
    "Mỗi order_id chỉ có 1 dòng trong orders": orders.order_id.is_unique,
    "Mỗi SKU-tháng chỉ có 1 dòng trong inventory": not inv.duplicated(["product_id", "snapshot_date"]).any(),
    "Mọi đơn trong order_items đều có trong orders": oi.order_id.isin(orders.order_id).all(),
    "Mọi SKU trong order_items đều có trong products": oi.product_id.isin(prod.product_id).all(),
    "Mọi SKU trong inventory đều có trong products": inv.product_id.isin(prod.product_id).all(),
    "Mọi đơn trong returns đều có trong orders": ret.order_id.isin(orders.order_id).all(),
    "Mọi đơn trong reviews đều có trong orders": rev.order_id.isin(orders.order_id).all(),
}
for k, v in keys.items():
    print(f"  {k:52s} {'Đúng' if v else 'SAI'}")

# %% [markdown]
# **Kết quả**
# - Có 13 bảng, dữ liệu từ 07/2012 đến 12/2022.
# - Không có mã bị trùng, và các bảng nối được với nhau.
# - Không bảng nào có mã cửa hàng hay mã kho.
#
# **Ý nghĩa cho bài toán:** Bảng chính là `inventory`, có sẵn lượng bán, nhập và tồn theo từng SKU mỗi tháng. Vì không có mã cửa hàng, ta coi doanh nghiệp có **một kho chung**.

# %% [markdown]
# ## 1. Số lượng bán có đáng tin không?
#
# **Câu hỏi:** Lượng bán xuất hiện ở hai nơi: `units_sold` (bảng tồn kho) và `quantity` (bảng đơn hàng). Hai nguồn có khớp nhau không?

# %%
section("1. ĐỐI SOÁT NGUỒN")
inv["ym"] = pd.PeriodIndex(inv.snapshot_date, freq="M")
inv = inv.sort_values(["product_id", "ym"]).reset_index(drop=True)
orders["ym"] = pd.PeriodIndex(orders.order_date, freq="M")
oi = oi.merge(orders[["order_id", "ym", "order_status", "device_type", "order_source"]], on="order_id")
oi = oi.merge(prod[["product_id", "category", "price"]], on="product_id")

# Công thức tồn kho
prev = inv.groupby("product_id").stock_on_hand.shift()
d = (inv.stock_on_hand - (prev + inv.units_received - inv.units_sold)).dropna()
print(f"Công thức tồn[t] = tồn[t-1] + nhập − bán khớp: {(d == 0).mean():.1%} ({len(d):,} dòng)")

# units_sold so với số lượng đặt theo từng trạng thái đơn
qty_status = oi.pivot_table(index=["product_id", "ym"], columns="order_status", values="quantity",
                            aggfunc="sum", fill_value=0)
rec = inv.set_index(["product_id", "ym"])[["units_sold"]].join(qty_status, how="left").fillna(0)
rec["all_non_cancelled"] = rec.drop(columns=["units_sold", "cancelled"], errors="ignore").sum(axis=1)
print(f"\nTổng units_sold (inventory): {inv.units_sold.sum():,}")
print(f"Tổng quantity (order_items, mọi trạng thái): {oi.quantity.sum():,}")
cand = [c for c in rec.columns if c != "units_sold"]
match = pd.DataFrame({
    "tổng lượng đặt": rec[cand].sum(),
    "units_sold / lượng đặt": inv.units_sold.sum() / rec[cand].sum(),
    "% dòng khớp đúng": [(rec.units_sold == rec[c]).mean() for c in cand],
    "tương quan": [rec.units_sold.corr(rec[c]) for c in cand],
}).round(3)
print("\nSo với từng trạng thái đơn:\n", match.to_string())

rec = rec.reset_index().merge(prod[["product_id", "category"]], on="product_id")
rec["ratio"] = rec.units_sold / rec.all_non_cancelled.replace(0, np.nan)
print("\nunits_sold / lượng đặt (không tính đơn hủy), theo category:\n",
      rec.groupby("category").ratio.describe()[["count", "25%", "50%", "75%"]].round(3).to_string())
rec["year"] = rec.ym.dt.year
print("\nTỷ lệ này theo năm (trung vị):\n", rec.groupby("year").ratio.median().round(3).to_string())

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
s = rec.sample(min(20000, len(rec)), random_state=0)
ax[0].scatter(s.all_non_cancelled, s.units_sold, s=3, alpha=.3)
lim = s[["all_non_cancelled", "units_sold"]].quantile(.99).max()
ax[0].plot([0, lim], [0, lim], "r--", lw=1, label="y = x")
ax[0].set(xlim=(0, lim), ylim=(0, lim), xlabel="Lượng đặt trong đơn hàng", ylabel="units_sold trong bảng tồn kho",
          title="Hai nguồn đi cùng nhau (mỗi điểm = 1 SKU trong 1 tháng)")
ax[0].legend()
rec.ratio.clip(upper=2).hist(bins=60, ax=ax[1])
ax[1].set(title="units_sold bằng bao nhiêu phần lượng đặt?", xlabel="Tỷ lệ (giá trị trên 2 gộp vào 2)", ylabel="Số SKU-tháng")
save(fig, "1_reconciliation")

# sales.csv so với order_items và payments
oi["net"] = oi.unit_price * oi.quantity - oi.discount_amount
daily_oi = oi[oi.order_status != "cancelled"].merge(orders[["order_id", "order_date"]], on="order_id") \
    .groupby("order_date").net.sum()
pay = raw["payments"].merge(orders[["order_id", "order_date"]], on="order_id").groupby("order_date").payment_value.sum()
sc = sales.set_index("Date")[["Revenue"]].join(daily_oi.rename("oi_net")).join(pay.rename("payments"))
print("\nsales.Revenue so với order_items (net, không hủy) và payments, theo ngày:")
print(f"  corr(Revenue, oi_net)   = {sc.Revenue.corr(sc.oi_net):.3f}, tỷ lệ tổng = {sc.Revenue.sum() / sc.oi_net.sum():.3f}")
print(f"  corr(Revenue, payments) = {sc.Revenue.corr(sc.payments):.3f}, tỷ lệ tổng = {sc.Revenue.sum() / sc.payments.sum():.3f}")

# %% [markdown]
# **Kết quả**
# - `units_sold` thường bằng khoảng **31%** lượng đặt (trung vị). Con số này gần như không đổi ở mọi category và mọi năm.
# - Hai nguồn tăng giảm cùng nhau gần như hoàn toàn (tương quan 0,988).
# - Công thức *tồn tháng này = tồn tháng trước + nhập − bán* đúng 100%.
# - Doanh thu trong `sales` không khớp hẳn với bảng đơn hàng (cao hơn khoảng 15%).
#
# **Ý nghĩa cho bài toán:** Dùng `units_sold` để dự báo là hợp lý, vì nó khớp với nhập và tồn. Không dùng `sales`. Dữ liệu không cho biết vì sao tỷ lệ là 31%, nên không quy đổi `units_sold` ra doanh thu toàn công ty.

# %% [markdown]
# ## 2. Dữ liệu có lỗi hay cột nào không nên dùng?
#
# **Câu hỏi:** Có bị thiếu, trùng, hay cột nào ghi số liệu vô lý không?

# %%
section("2. CHẤT LƯỢNG DỮ LIỆU")
q = pd.DataFrame({k: {"ô trống": int(d.isna().sum().sum()), "dòng trùng": int(d.duplicated().sum())}
                  for k, d in raw.items()}).T
print(q.to_string())
print("\nCột có ô trống:")
for k, d in raw.items():
    n = d.isna().mean()
    n = n[n > 0]
    if len(n):
        print(f"  {k}: " + ", ".join(f"{c}={v:.1%}" for c, v in n.items()))

num = ["stock_on_hand", "units_received", "units_sold", "stockout_days", "days_of_supply",
       "fill_rate", "sell_through_rate"]
print("\nCác cột số trong inventory:\n", inv[num].describe(percentiles=[.5, .9, .99]).T.round(2).to_string())

dim = pd.to_datetime(inv.snapshot_date).dt.days_in_month
checks = {
    "Có cờ hết hàng": (inv.stockout_flag == 1).mean(),
    "Có cờ tồn dư": (inv.overstock_flag == 1).mean(),
    "Vừa hết hàng vừa tồn dư (vô lý)": ((inv.stockout_flag == 1) & (inv.overstock_flag == 1)).mean(),
    "Có cờ cần đặt hàng": (inv.reorder_flag == 1).mean(),
    "Có ít nhất 1 ngày hết hàng": (inv.stockout_days > 0).mean(),
    "Cờ hết hàng khớp với số ngày hết hàng": (inv.stockout_flag == (inv.stockout_days > 0)).mean(),
    "fill_rate khớp với số ngày hết hàng": np.isclose(inv.fill_rate, 1 - inv.stockout_days / dim, atol=1e-3).mean(),
    "Tồn cuối tháng bằng 0": (inv.stock_on_hand == 0).mean(),
    "Tồn đủ bán hơn 1 năm": (inv.days_of_supply > 365).mean(),
}
for k, v in checks.items():
    print(f"{k:45s} {v:.1%}")
print(f"stock_on_hand nhỏ nhất: {inv.stock_on_hand.min()}")

# days_of_supply có phải stock / (sold/30)?
dos_calc = inv.stock_on_hand / (inv.units_sold / 30)
print(f"days_of_supply ≈ stock/(sold/30): {np.isclose(inv.days_of_supply, dos_calc, rtol=.02).mean():.1%}")

print("\norder_items: quantity ≤ 0:", (oi.quantity <= 0).sum(), "| unit_price ≤ 0:", (oi.unit_price <= 0).sum(),
      "| discount > giá trị dòng:", (oi.discount_amount > oi.unit_price * oi.quantity).sum())
print("promo_id_2 khác rỗng:", oi.promo_id_2.notna().sum())

fig, ax = plt.subplots(1, 3, figsize=(14, 3.6))
np.log10(inv.units_sold).hist(bins=50, ax=ax[0]); ax[0].set(title="Lượng bán mỗi SKU-tháng", xlabel="log10: 0 = 1 cái, 1 = 10 cái, 2 = 100 cái", ylabel="Số SKU-tháng")
np.log10(inv.days_of_supply).hist(bins=50, ax=ax[1]); ax[1].set(title="Tồn đủ bán trong bao nhiêu ngày", xlabel="log10: 2 = 100 ngày, 3 = 1.000 ngày")
inv.fill_rate.hist(bins=50, ax=ax[2]); ax[2].set(title="Tỷ lệ đáp ứng (fill_rate)", xlabel="1 = đáp ứng đủ")
save(fig, "2_distributions")

# %% [markdown]
# **Kết quả**
# - Dữ liệu sạch: không có dòng trùng. Ô trống chỉ nằm ở các cột khuyến mãi, và trống nghĩa là "không áp dụng".
# - **Các cột về hết hàng không đáng tin.** Hơn một nửa số dòng (50,6%) vừa bị ghi "hết hàng" vừa bị ghi "tồn dư". Tồn cuối tháng không bao giờ bằng 0.
# - Cờ cần đặt hàng (`reorder_flag`) luôn bằng 0, nên không có thông tin gì.
# - 38,6% số dòng có tồn đủ bán **hơn 1 năm**.
#
# **Ý nghĩa cho bài toán:** Bỏ các cột hết hàng, dùng thẳng `units_sold` làm nhu cầu. Dấu hiệu tồn dư đã thấy rõ ngay từ đây.

# %% [markdown]
# ## 3. Mỗi SKU bán được bao lâu?
#
# **Câu hỏi:** SKU có bán đều mỗi tháng không? Bao nhiêu SKU đã ngừng bán?

# %%
section("3. VÒNG ĐỜI SKU")
life = inv.groupby("product_id").agg(first=("ym", "min"), last=("ym", "max"), n_rows=("ym", "size"))
life["span"] = (life["last"] - life["first"]).apply(lambda x: x.n) + 1
life["gaps"] = life.span - life.n_rows
end = inv.ym.max()
print(f"SKU trong products: {prod.product_id.nunique():,} | có trong inventory: {len(life):,} | "
      f"chưa từng có trong inventory: {(~prod.product_id.isin(inv.product_id)).sum():,}")
print(f"SKU trong order_items nhưng không trong inventory: {len(set(oi.product_id) - set(inv.product_id))}")
print("\nSố tháng có dữ liệu mỗi SKU:\n", life.n_rows.describe().round(1).to_string())
print(f"\nTổng số tháng không bán xen giữa: {life.gaps.sum():,} | "
      f"SKU có ít nhất 1 tháng như vậy: {(life.gaps > 0).mean():.1%}")
print(f"SKU không bán trong {end} (lần bán cuối trước đó): {(life['last'] < end).mean():.1%}")
print(f"SKU có < 12 tháng dữ liệu: {(life.n_rows < 12).mean():.1%} | < 24: {(life.n_rows < 24).mean():.1%}")

# Tháng khuyết có thật sự không bán?
oi_m = oi[oi.order_status != "cancelled"].groupby(["product_id", "ym"]).quantity.sum()
has_inv = pd.MultiIndex.from_frame(inv[["product_id", "ym"]])
print(f"SKU-tháng có đơn nhưng không có dòng inventory: {(~oi_m.index.isin(has_inv)).mean():.1%}")

# Không bán N tháng cuối -> coi là ngừng: thời gian im lặng trước khi quay lại
gap_len = inv.groupby("product_id").ym.diff().dropna().apply(lambda x: x.n) - 1
gap_len = gap_len[gap_len > 0]
print("\nMỗi lần ngừng bán kéo dài mấy tháng:\n", gap_len.describe(percentiles=[.5, .9, .95, .99]).round(1).to_string())

fig, ax = plt.subplots(1, 3, figsize=(14, 3.6))
life.n_rows.hist(bins=40, ax=ax[0]); ax[0].set(title="Mỗi SKU bán được bao nhiêu tháng", xlabel="Số tháng có bán", ylabel="Số SKU")
life["first"].dt.year.value_counts().sort_index().plot.bar(ax=ax[1], title="Năm bắt đầu bán", xlabel="", ylabel="Số SKU")
life["last"].dt.year.value_counts().sort_index().plot.bar(ax=ax[2], title="Năm bán lần cuối", xlabel="", ylabel="Số SKU")
save(fig, "3_lifecycle")

# %% [markdown]
# **Kết quả**
# - Trong 2.412 SKU của danh mục, chỉ **1.624 SKU** từng bán. 788 SKU còn lại chưa bán được cái nào.
# - Một SKU thường (trung vị) có 27 tháng bán hàng. Gần 1/4 số SKU có dưới 12 tháng.
# - 80% SKU có những tháng không bán xen giữa. Các lần ngừng này thường ngắn: 95% không quá 12 tháng.
#
# **Ý nghĩa cho bài toán:** SKU không bán quá 12 tháng thì khó bán lại, nên coi là **hàng chết**: không dự báo và không nhập thêm. Nhiều SKU có ít lịch sử, nên dùng một mô hình học chung từ mọi SKU thay vì mỗi SKU một mô hình.

# %% [markdown]
# ## 4. Nhu cầu có quy luật không?
#
# **Câu hỏi:** Lượng bán có theo mùa không? Có thay đổi lớn theo thời gian không? SKU nào quan trọng nhất?
#
# **Cách làm:** Bảng tồn kho chỉ có dòng ở tháng SKU có bán. Ta thêm các tháng còn thiếu với lượng bán bằng 0, tính từ tháng bán đầu đến tháng bán cuối của mỗi SKU.

# %%
section("4. MẪU HÌNH NHU CẦU")
grid = pd.concat([pd.DataFrame({"product_id": pid, "ym": pd.period_range(r["first"], r["last"], freq="M")})
                  for pid, r in life.iterrows()], ignore_index=True)
grid = grid.merge(inv[["product_id", "ym", "units_sold", "units_received", "stock_on_hand",
                       "stockout_days", "days_of_supply"]], on=["product_id", "ym"], how="left")
grid["observed"] = grid.units_sold.notna()
grid[["units_sold", "units_received"]] = grid[["units_sold", "units_received"]].fillna(0)
grid["stock_on_hand"] = grid.groupby("product_id").stock_on_hand.ffill()
grid = grid.merge(prod[["product_id", "category", "segment", "size", "color", "price", "cogs"]], on="product_id")
print(f"Sau khi thêm tháng thiếu: {len(grid):,} dòng SKU-tháng | tháng không bán: {(grid.units_sold == 0).mean():.1%}")

monthly = grid.groupby(["ym", "category"]).units_sold.sum().unstack(fill_value=0)
total = monthly.sum(axis=1)
fig, ax = plt.subplots(2, 1, figsize=(13, 7))
monthly.plot(ax=ax[0], lw=1, title="Lượng bán theo tháng, từng category", xlabel="", ylabel="Sản phẩm")
active = grid.groupby("ym").product_id.nunique()          # SKU đang trong vòng đời bán, dùng cho chỉ số mùa vụ
selling = inv.groupby("ym").product_id.nunique()          # SKU thật sự có bán trong tháng, dùng để vẽ
ax2 = ax[1].twinx()
total.plot(ax=ax[1], color="C0", label="Tổng lượng bán (trục trái)", xlabel="")
selling.plot(ax=ax2, color="C1", ls="--", label="Số SKU có bán (trục phải)")
ax2.set_ylim(0, selling.max() * 1.25)                     # chừa chỗ phía trên cho chú thích
ax[1].set_ylim(0, total.max() * 1.25)
ax[1].set_title("Từ 2019 lượng bán giảm mạnh, dù số SKU có bán không giảm tương ứng")
ax[1].legend(loc="upper left"); ax2.legend(loc="upper right")
save(fig, "4_trend")

# Mùa vụ: chỉ số theo tháng trong năm (bình quân trên mỗi SKU hoạt động, chuẩn hóa = 1)
per_sku = (total / active).to_frame("u")
per_sku["month"] = per_sku.index.month
per_sku["year"] = per_sku.index.year
season = per_sku.groupby("month").u.mean() / per_sku.u.mean()
print("\nChỉ số mùa vụ (1 = tháng trung bình, 1.45 = bán hơn trung bình 45%):\n", season.round(2).to_string())
heat = per_sku.pivot_table(index="year", columns="month", values="u")
fig, ax = plt.subplots(1, 2, figsize=(14, 4))
season.plot.bar(ax=ax[0], title="Mùa vụ: 1 = tháng trung bình", xlabel="Tháng", ylabel="Chỉ số", rot=0)
ax[0].axhline(1, color="r", lw=.8)
im = ax[1].imshow(heat, aspect="auto", cmap="viridis")
ax[1].set(xticks=range(12), xticklabels=range(1, 13), yticks=range(len(heat)), yticklabels=heat.index,
          xlabel="Tháng", title="Lượng bán trung bình mỗi SKU (càng sáng càng cao)")
fig.colorbar(im, ax=ax[1])
save(fig, "4_seasonality")

# Tự tương quan của chuỗi tổng (bình quân / SKU)
ac = {lag: per_sku.u.autocorr(lag) for lag in [1, 2, 3, 6, 12, 24]}
print("\nLượng bán tháng này giống k tháng trước đến mức nào (tổng thể):", {k: round(float(v), 2) for k, v in ac.items()})
# Tự tương quan trong từng SKU (trung vị)
g = grid.groupby("product_id").units_sold
sku_ac = {lag: (grid.units_sold.groupby(grid.product_id).transform(lambda s: s.shift(lag)))
          for lag in [1, 3, 12]}
print("Như trên, tính trên từng SKU-tháng:",
      {k: round(float(grid.units_sold.corr(v)), 2) for k, v in sku_ac.items()})

# ADI / CV² (Syntetos–Boylan)
def adi_cv2(s):
    nz = s[s > 0]
    if len(nz) < 2:
        return pd.Series({"ADI": np.nan, "CV2": np.nan})
    return pd.Series({"ADI": len(s) / len(nz), "CV2": (nz.std() / nz.mean()) ** 2})

sb = g.apply(adi_cv2).unstack()
sb["class"] = np.select(
    [(sb.ADI < 1.32) & (sb.CV2 < .49), (sb.ADI < 1.32), (sb.CV2 < .49)],
    ["smooth", "erratic", "intermittent"], "lumpy")
sb.loc[sb.ADI.isna(), "class"] = "quá ít dữ liệu"
print("\nKiểu nhu cầu của SKU (smooth = đều, erratic = lượng thất thường, intermittent = bán thưa, lumpy = vừa thưa vừa thất thường):\n", sb["class"].value_counts().to_string())

# ABC
abc = grid.groupby("product_id").units_sold.sum().sort_values(ascending=False)
cum = abc.cumsum() / abc.sum()
abc_cls = pd.cut(cum, [0, .8, .95, 1], labels=list("ABC"))
print("\nNhóm ABC (A = các SKU tạo 80% lượng bán, B = 15% tiếp theo, C = 5% cuối):\n", abc_cls.value_counts().sort_index().to_string())
print(f"Top 20% SKU bán chạy nhất chiếm {abc.head(int(len(abc) * .2)).sum() / abc.sum():.1%} lượng bán")

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
for c, d in sb.dropna().groupby("class"):
    ax[0].scatter(d.ADI, d.CV2, s=6, label=f"{c} ({len(d)})")
ax[0].axvline(1.32, color="k", lw=.7); ax[0].axhline(.49, color="k", lw=.7)
ax[0].set(xscale="log", xlabel="ADI: càng lớn càng bán thưa", ylabel="CV²: càng lớn càng thất thường", title="Kiểu nhu cầu (mỗi điểm = 1 SKU)"); ax[0].legend(fontsize=8)
ax[1].plot(np.arange(1, len(cum) + 1) / len(cum), cum.values)
ax[1].set(xlabel="Tỷ lệ SKU (bán chạy nhất trước)", ylabel="Tỷ lệ lượng bán cộng dồn", title="Ít SKU tạo ra phần lớn lượng bán")
save(fig, "4_demand_class")

print("\nLượng bán theo segment (tổng, trung bình mỗi SKU-tháng):\n", grid.groupby("segment").units_sold.agg(["sum", "mean"]).round(2).to_string())

# %% [markdown]
# **Kết quả**
# - **Mùa vụ rõ và lặp lại hằng năm:** cao điểm tháng 4–6 (cao hơn trung bình 34–45%), thấp nhất tháng 1 (thấp hơn 44%). Riêng Outdoor có thêm một đỉnh vào tháng 12.
# - **Lượng bán giảm mạnh từ 2019:** năm 2019 thấp hơn 2018 khoảng 40% và đến 2022 chưa hồi phục. Số SKU có bán không giảm theo, nên mỗi SKU bán được ít hơn. Dữ liệu không cho biết nguyên nhân.
# - **Đa số SKU bán không đều:** chỉ 299 trên 1.624 SKU có nhu cầu đều đặn (*smooth*).
# - **Lượng bán rất tập trung:** 20% SKU bán chạy nhất chiếm 82% lượng bán.
#
# **Ý nghĩa cho bài toán:** Nhu cầu có quy luật nên dự báo được, nhất là nhờ mùa vụ. Mô hình cần biết mốc 2019 để không dự báo theo mức bán cũ. Vì nhu cầu từng SKU thất thường, cần có thêm **tồn kho an toàn**. Nên kiểm soát kỹ nhất nhóm SKU bán chạy.

# %% [markdown]
# ## 5. Đang tồn thừa bao nhiêu, và vì sao?
#
# **Câu hỏi:** Đây là phần trọng tâm. Hàng thừa trị giá bao nhiêu, nằm ở đâu, và do đâu mà có?
#
# **Cách làm:** Lấy tồn kho cuối 12/2022 của từng SKU, so với lượng bán trung bình mỗi tháng trong 12 tháng gần nhất (cùng quy tắc với `scr/inventory/stock_health.py`):
# - **Hàng chết:** 12 tháng không bán được cái nào → toàn bộ tồn là thừa.
# - **Tồn thừa:** tồn đủ bán hơn 3 tháng → phần vượt 3 tháng là thừa.
# - **Bình thường:** các SKU còn lại.
#
# *Ví dụ: tồn 100 cái, mỗi tháng bán 10 cái → đủ bán 10 tháng → thừa 100 − 3 × 10 = 70 cái.*

# %%
section("5. ĐỘNG THÁI TỒN KHO")
flows = inv.groupby("ym")[["units_sold", "units_received"]].sum()
# Tổng tồn của MỌI SKU, kể cả SKU đã ngừng bán: hàng vẫn nằm trong kho nên giữ nguyên số tồn cuối cùng.
stock_all = inv.pivot(index="ym", columns="product_id", values="stock_on_hand").ffill().sum(axis=1)
fig, ax = plt.subplots(1, 2, figsize=(14, 4))
flows.rename(columns={"units_sold": "Bán", "units_received": "Nhập"}).plot(
    ax=ax[0], lw=1, title="Tháng nào cũng nhập nhiều hơn bán", xlabel="", ylabel="Sản phẩm")
stock_all.plot(ax=ax[1], title="Tổng tồn kho chỉ tăng, không giảm (mọi SKU)", xlabel="", ylabel="Sản phẩm")
ax[1].set_ylim(0)
save(fig, "5_flows")

yearly = flows.groupby(flows.index.year).sum()
yearly["nhập / bán"] = (yearly.units_received / yearly.units_sold).round(2)
yearly["tồn cuối năm"] = stock_all.groupby(stock_all.index.year).last().astype(int)
print("Bán, nhập và tồn theo năm:\n", yearly.astype({"units_sold": int, "units_received": int}).to_string())

# ── Đo hàng thừa tại cuối tháng cuối cùng ──
COVER_MONTHS = 3                                                        # tồn đủ bán quá 3 tháng là thừa
recent = inv[inv.ym > end - 12].groupby("product_id").units_sold.sum()  # lượng bán 12 tháng gần nhất
health = inv.groupby("product_id").agg(stock=("stock_on_hand", "last"), first=("ym", "min"))
# SKU mới bán chưa đủ 12 tháng thì chỉ chia cho số tháng đã có mặt
months = health["first"].apply(lambda m: min((end - m).n + 1, 12))
health["monthly"] = recent.reindex(health.index).fillna(0) / months
health = health.join(prod.set_index("product_id")[["category", "cogs"]])
health["excess"] = (health.stock - COVER_MONTHS * health.monthly).clip(lower=0)
health["status"] = np.select([health.monthly == 0, health.excess > 0], ["Hàng chết", "Tồn thừa"], "Bình thường")
health["stock_value"] = health.stock * health.cogs                     # tính theo giá vốn
health["excess_value"] = health.excess * health.cogs


def excess_table(by):
    """Tổng hợp tồn và hàng thừa theo một cột; giá trị tính bằng triệu (dữ liệu không ghi đơn vị tiền)."""
    d = health.groupby(by).agg(so_sku=("stock", "size"), ton=("stock", "sum"),
                               gia_tri_ton=("stock_value", "sum"), gia_tri_thua=("excess_value", "sum"))
    d["ty_le_thua"] = (d.gia_tri_thua / d.gia_tri_ton).map("{:.0%}".format)
    d[["gia_tri_ton", "gia_tri_thua"]] = (d[["gia_tri_ton", "gia_tri_thua"]] / 1e6).round(1)
    return d.rename(columns={"so_sku": "số SKU", "ton": "tồn (sản phẩm)", "gia_tri_ton": "giá trị tồn (triệu)",
                             "gia_tri_thua": "giá trị thừa (triệu)", "ty_le_thua": "% giá trị thừa"})


print(f"\nTồn kho cuối {end}: {health.stock.sum():,} sản phẩm, giá vốn {health.stock_value.sum() / 1e6:,.1f} triệu")
print(f"Hàng thừa: {health.excess.sum():,.0f} sản phẩm, giá vốn {health.excess_value.sum() / 1e6:,.1f} triệu "
      f"= {health.excess_value.sum() / health.stock_value.sum():.0%} giá trị tồn")
print("\nTheo tình trạng:\n", excess_table("status").to_string())
print("\nTheo category:\n", excess_table("category").to_string())

fig, ax = plt.subplots(1, 2, figsize=(13, 4))
bars = health.groupby("status").stock_value.sum().div(1e6).reindex(["Tồn thừa", "Hàng chết", "Bình thường"])
bars.plot.bar(ax=ax[0], rot=0, color=["C1", "C3", "C2"], xlabel="", ylabel="Triệu (giá vốn)", title="Giá trị tồn theo tình trạng SKU")
ax[0].bar_label(ax[0].containers[0], fmt="{:,.0f}")
cat_value = health.groupby("category")[["stock_value", "excess_value"]].sum().div(1e6)
cat_value["Cần dùng"] = cat_value.stock_value - cat_value.excess_value
cat_value.rename(columns={"excess_value": "Thừa"})[["Cần dùng", "Thừa"]].sort_values("Thừa", ascending=False).plot.bar(
    ax=ax[1], stacked=True, rot=0, color=["C2", "C1"], xlabel="", ylabel="Triệu (giá vốn)", title="Hàng thừa nằm ở category nào")
save(fig, "5_excess")

# ── Lượng nhập được quyết định thế nào? ──

obs = grid[grid.observed]
print(f"\nTháng có bán thì cũng có nhập: {(obs.units_received > 0).mean():.1%}")
print(f"Tháng có nhập, tính trên mọi tháng: {(grid.units_received > 0).mean():.1%}")
r = obs.units_received / obs.units_sold
print("Nhập / bán, trên từng SKU-tháng:\n", r.describe(percentiles=[.1, .5, .9]).round(2).to_string())
print(f"Tương quan giữa nhập và bán cùng tháng: {obs.units_received.corr(obs.units_sold):.3f}")
lagged = grid.groupby("product_id").units_sold.shift(1)
print(f"Tương quan giữa nhập và bán tháng trước: {grid.units_received.corr(lagged):.3f}")

turn = grid.groupby("category").apply(
    lambda d: pd.Series({"units_sold": d.units_sold.sum(), "tồn TB": d.stock_on_hand.mean(),
                         "vòng quay/năm": d.units_sold.sum() / d.stock_on_hand.sum() * 12,
                         "tỷ lệ báo hết hàng": (d.stockout_days > 0).mean()}), include_groups=False)
print("\nVòng quay tồn kho theo category (chỉ tính khi SKU còn bán):\n", turn.round(2).to_string())

obs = obs.assign(stock_q=pd.qcut(obs.stock_on_hand, 5, duplicates="drop"))
print("\nTỷ lệ báo hết hàng theo mức tồn kho (từ thấp đến cao):\n",
      obs.groupby("stock_q", observed=True).stockout_days.agg(lambda s: (s > 0).mean()).round(3).to_string())

# %% [markdown]
# **Kết quả**
# - **Khoảng 91% giá trị tồn kho là hàng thừa:** 810 trên 887 triệu theo giá vốn.
# - **852 SKU là hàng chết**, chiếm hơn nửa số SKU và khoảng 1/3 giá trị tồn.
# - **Streetwear chứa nhiều nhất:** khoảng 81% giá trị hàng thừa.
# - **Nguyên nhân trực tiếp là nhập luôn nhiều hơn bán.** Mỗi năm nhập gấp 1,15–1,18 lần lượng bán, nên tồn tăng liên tục từ khoảng 33.000 (cuối 2012) lên 198.000 sản phẩm (cuối 2022).
# - Lượng nhập đi sát lượng bán cùng tháng (tương quan 0,998) và không giảm lại khi kho đã đầy.
#
# **Ý nghĩa cho bài toán:** Vấn đề lớn nhất là **thừa hàng**. Quyết định nhập phải nhìn vào **tồn hiện có**: SKU còn nhiều hàng thì ngừng nhập, chỉ nhập khi tồn xuống dưới điểm đặt hàng lại (ROP).

# %% [markdown]
# ## 6. Giảm giá có giúp bán nhiều hơn không?
#
# **Câu hỏi:** Nếu muốn xả hàng tồn, khuyến mãi có phải là cách hiệu quả không?

# %%
section("6. KHUYẾN MÃI VÀ GIÁ")
promo["start_date"] = pd.to_datetime(promo.start_date)
promo["end_date"] = pd.to_datetime(promo.end_date)
print(f"Số chương trình khuyến mãi: {len(promo)}")
print("Áp dụng cho:", promo.applicable_category.fillna("(toàn sàn)").value_counts().to_dict())

# Số ngày khuyến mãi theo (tháng, category); NaN = toàn sàn
cats = prod.category.unique()
rows = []
for _, p in promo.iterrows():
    days = pd.date_range(p.start_date, p.end_date, freq="D")
    for c in ([p.applicable_category] if pd.notna(p.applicable_category) else cats):
        rows.append(pd.DataFrame({"ym": days.to_period("M"), "category": c}))
pdays = pd.concat(rows).groupby(["ym", "category"]).size().rename("promo_days").reset_index()
grid = grid.merge(pdays, on=["ym", "category"], how="left")
grid["promo_days"] = grid.promo_days.fillna(0)
grid["has_promo"] = grid.promo_days > 0
up = grid.groupby(["category", "has_promo"]).units_sold.mean().unstack()
up["chênh lệch"] = up[True] / up[False] - 1
print("\nLượng bán trung bình mỗi SKU, tháng không có (False) và có (True) khuyến mãi:\n", up.round(3).to_string())

# Uplift trong cùng SKU (loại khác biệt giữa SKU)
dm = grid.units_sold / grid.groupby("product_id").units_sold.transform("mean")
print(f"So trong cùng SKU: bán tháng có khuyến mãi / tháng không có = {dm[grid.has_promo].mean() / dm[~grid.has_promo].mean():.3f}")

nc = oi[oi.order_status != "cancelled"].copy()
nc["disc_rate"] = nc.discount_amount / (nc.unit_price * nc.quantity)
print(f"\nDòng đơn có giảm giá: {(nc.discount_amount > 0).mean():.1%} | có promo_id: {nc.promo_id.notna().mean():.1%}")
print("Tỷ lệ giảm giá (dòng có giảm):\n", nc.loc[nc.discount_amount > 0, "disc_rate"].describe().round(3).to_string())
print("unit_price / price niêm yết:\n", (nc.unit_price / nc.price).describe().round(3).to_string())

# Độ co giãn theo giá trong SKU: log(units_sold) ~ log(giá TB tháng), đã trừ trung bình SKU
pm = nc.assign(rev=nc.unit_price * nc.quantity).groupby(["product_id", "ym"]).agg(rev=("rev", "sum"), q=("quantity", "sum"))
pm["avg_price"] = pm.rev / pm.q
e = inv.merge(pm.avg_price.reset_index(), on=["product_id", "ym"])
e["lp"] = np.log(e.avg_price)
e["lq"] = np.log(e.units_sold)
e = e[e.groupby("product_id").ym.transform("size") >= 12]
for c in ["lp", "lq"]:
    e[c] -= e.groupby("product_id")[c].transform("mean")
print(f"\nĐộ co giãn theo giá (−1 = giá giảm 1% thì bán tăng 1%; 0 = giá không ảnh hưởng; {e.product_id.nunique()} SKU): {np.polyfit(e.lp, e.lq, 1)[0]:.3f}")

fig, ax = plt.subplots(1, 2, figsize=(13, 4))
up.drop(columns="chênh lệch").rename(columns={False: "Không khuyến mãi", True: "Có khuyến mãi"}).plot.bar(ax=ax[0], rot=0, xlabel="", ylabel="Sản phẩm / SKU / tháng", title="Tháng có khuyến mãi không bán nhiều hơn")
ax[0].legend(title="")
pdays.pivot_table(index="ym", columns="category", values="promo_days").fillna(0).sum(axis=1) \
    .plot(ax=ax[1], xlabel="", ylabel="Số ngày (cộng 4 category)", title="Lịch khuyến mãi lặp lại gần như giống nhau mỗi năm")
save(fig, "6_promo")

# %% [markdown]
# **Kết quả**
# - Tháng có khuyến mãi bán **ít hơn** tháng không có từ 9% đến 20%.
# - Giá gần như không ảnh hưởng đến lượng bán (độ co giãn −0,03).
#
# **Cẩn thận khi kết luận:** Lịch khuyến mãi lặp lại vào những tháng gần như cố định mỗi năm, nên chưa tách được ảnh hưởng của khuyến mãi khỏi ảnh hưởng của mùa vụ. Không nên nói "khuyến mãi làm giảm lượng bán".
#
# **Ý nghĩa cho bài toán:** Chưa có bằng chứng rằng giảm giá sẽ giúp xả hàng tồn. Nên ưu tiên **ngừng nhập** SKU đang thừa trước. Không đưa khuyến mãi vào mô hình.

# %% [markdown]
# ## 7. Các bảng khác có giúp dự báo không?
#
# **Câu hỏi:** Hàng trả lại, đánh giá của khách và lượt truy cập web có liên quan đến lượng bán không?

# %%
section("7. BẢNG PHỤ")
ret = ret.merge(orders[["order_id", "order_date", "ym"]], on="order_id").merge(prod[["product_id", "category"]], on="product_id")
lag_days = (pd.to_datetime(ret.return_date) - pd.to_datetime(ret.order_date)).dt.days
print("Khách trả hàng sau bao nhiêu ngày:", lag_days.describe()[["min", "50%", "mean", "max"]].round(1).to_dict())
rr = (ret.groupby("category").return_quantity.sum() / nc.groupby("category").quantity.sum()).rename("return_rate")
print("\nTỷ lệ hàng bị trả theo category:\n", rr.round(3).to_string())
print("\nLý do trả hàng:\n", ret.return_reason.value_counts(normalize=True).round(3).to_string())

# Hoàn trả tháng trước vs units_sold tháng này (gom theo tháng đặt đơn)
rm = ret.groupby(["product_id", "ym"]).return_quantity.sum().rename("ret_q").reset_index()
grid = grid.merge(rm, on=["product_id", "ym"], how="left")
grid["ret_q"] = grid.ret_q.fillna(0)

rev["ym"] = pd.PeriodIndex(rev.review_date, freq="M")
print("\nĐánh giá của khách (1–5 sao):\n", rev.rating.value_counts(normalize=True).sort_index().round(3).to_string())
rvm = rev.groupby(["product_id", "ym"]).rating.agg(rating_mean="mean", n_reviews="size").reset_index()
grid = grid.merge(rvm, on=["product_id", "ym"], how="left")

web["ym"] = pd.PeriodIndex(web.date, freq="M")
print(f"\nweb_traffic: {web.date.min()} → {web.date.max()}, nguồn: {web.traffic_source.value_counts().to_dict()}")
wm = web.groupby("ym")[["sessions", "unique_visitors", "page_views"]].sum()
wj = wm.join(total.rename("units_sold"), how="inner")
print("Tương quan giữa lượng bán và lượt truy cập k tháng trước:",
      {k: round(float(wj.units_sold.corr(wj.sessions.shift(k))), 3) for k in [0, 1, 2, 3]})
grid = grid.merge(wm.sessions.reset_index(), on="ym", how="left")

print("\nThiết bị đặt hàng:", orders.device_type.value_counts(normalize=True).round(3).to_dict())
print("Nguồn đơn hàng:", orders.order_source.value_counts(normalize=True).round(3).to_dict())
print("Trạng thái đơn:", orders.order_status.value_counts(normalize=True).round(3).to_dict())

# %% [markdown]
# **Kết quả**
# - Khoảng 3,6–3,9% hàng bị trả, gần như bằng nhau ở mọi category. Lý do phổ biến nhất là **sai size** (35%).
# - 72% đánh giá là 4–5 sao.
# - Lượt truy cập web liên quan yếu đến lượng bán (tương quan 0,24 trong cùng tháng, gần 0 nếu lấy tháng trước).
#
# **Ý nghĩa cho bài toán:** Các bảng này gần như không giúp dự báo, nên không đưa vào mô hình.

# %% [markdown]
# ## 8. Thông tin nào giúp dự báo tốt nhất?
#
# **Câu hỏi:** Trong các thông tin biết được **trước** tháng cần dự báo, cái nào liên quan nhiều nhất đến lượng bán tháng đó?
#
# **Cách làm:** Tính tương quan của từng biến với lượng bán. Số liệu phát sinh hằng tháng đều lấy từ tháng trước trở về, để không "nhìn trộm đáp án".
#
# **Cách đọc tên biến:** `lag_1` là lượng bán tháng trước, `lag_12` là cùng tháng năm ngoái, `rolling_mean_3` là trung bình 3 tháng gần nhất, đuôi `_prev` là giá trị của tháng trước.

# %%
section("8. TƯƠNG QUAN VỚI LƯỢNG BÁN THÁNG CẦN DỰ BÁO")
grid = grid.sort_values(["product_id", "ym"]).reset_index(drop=True)
gs = grid.groupby("product_id")
F = pd.DataFrame({"y": grid.units_sold})
for k in [1, 2, 3, 6, 12]:
    F[f"lag_{k}"] = gs.units_sold.shift(k)
sh = gs.units_sold.shift(1)
F["rolling_mean_3"] = sh.groupby(grid.product_id).transform(lambda s: s.rolling(3, min_periods=1).mean())
F["rolling_mean_6"] = sh.groupby(grid.product_id).transform(lambda s: s.rolling(6, min_periods=1).mean())
F["rolling_std_6"] = sh.groupby(grid.product_id).transform(lambda s: s.rolling(6, min_periods=2).std())
F["stock_prev"] = gs.stock_on_hand.shift(1)
F["log_dos_prev"] = np.log1p(gs.days_of_supply.shift(1))
F["received_prev"] = gs.units_received.shift(1)
F["stockout_prev"] = gs.stockout_days.shift(1)
F["ret_q_prev"] = gs.ret_q.shift(1)
F["rating_prev"] = gs.rating_mean.shift(1)
F["sessions_prev"] = gs.sessions.shift(1)
F["promo_days"] = grid.promo_days
F["month_sin"] = np.sin(2 * np.pi * grid.ym.dt.month / 12)
F["month_cos"] = np.cos(2 * np.pi * grid.ym.dt.month / 12)
F["price"] = grid.price
F["margin"] = (grid.price - grid.cogs) / grid.price
F["age_months"] = gs.cumcount()

corr = F.corr(method="spearman")
cov = F.notna().mean()
print(pd.DataFrame({"tương quan": corr.y.drop("y"), "tỷ lệ dòng có số liệu": cov.drop("y")})
      .sort_values("tương quan", key=abs, ascending=False).round(3).to_string())

high = corr.drop("y").drop(columns="y").abs().stack()
high = high[(high > .9) & (high.index.get_level_values(0) < high.index.get_level_values(1))]
print("\nCác cặp biến gần như trùng thông tin (tương quan > 0.9):\n", high.round(3).to_string() if len(high) else "  (không có)")

fig, ax = plt.subplots(figsize=(11, 9))
im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set(xticks=range(len(corr)), yticks=range(len(corr)))
ax.set_xticklabels(corr.columns, rotation=90, fontsize=8)
ax.set_yticklabels(corr.columns, fontsize=8)
fig.colorbar(im, ax=ax)
ax.set_title("Tương quan giữa các biến (y = lượng bán cần dự báo; đỏ đậm = cùng chiều mạnh)")
save(fig, "8_correlation")

print("\nLượng bán trung bình mỗi SKU-tháng theo thuộc tính sản phẩm:")
for c in ["category", "segment", "size", "color"]:
    print(f"  {c}:", grid.groupby(c).units_sold.mean().round(2).sort_values(ascending=False).to_dict())

# %% [markdown]
# **Kết quả**
# - **Lịch sử bán của chính SKU là thông tin mạnh nhất:** trung bình 3 tháng gần nhất (0,87), tháng trước (0,86), cùng tháng năm ngoái (0,77).
# - Giá, biên lợi nhuận, khuyến mãi, đánh giá, lượt truy cập và số ngày hết hàng gần như không liên quan (dưới 0,1).
# - Nhiều biến lịch sử bán mang thông tin gần trùng nhau.
#
# **Ý nghĩa cho bài toán:** Đặc trưng cho mô hình nên tập trung vào lịch sử bán và mùa vụ. XGBoost xử lý được các biến trùng thông tin; mô hình tuyến tính như Ridge thì khó hơn.

# %% [markdown]
# ## 9. Kết luận
#
# **Trả lời 3 câu hỏi ban đầu**
#
# 1. **Dữ liệu có dùng được không?** Có, trừ các cột về hết hàng. `units_sold` nhất quán với lượng nhập và tồn.
# 2. **Tồn thừa bao nhiêu, vì sao?** Khoảng **91% giá trị tồn** (810 trên 887 triệu theo giá vốn). Nguyên nhân trực tiếp là năm nào cũng nhập nhiều hơn bán 15–18%, kể cả khi kho đã đầy.
# 3. **Có dự báo được nhu cầu không?** Có. Lượng bán theo mùa rõ rệt và gắn chặt với lịch sử bán gần đây của SKU.
#
# **Từ phát hiện đến cách làm trong project**
#
# | Phát hiện | Project xử lý thế nào |
# |---|---|
# | Nhiều tháng SKU không bán | Thêm tháng thiếu với lượng bán 0 (`build_panel.py`) |
# | SKU ngừng quá 12 tháng khó bán lại | Không dự báo các SKU này |
# | Mùa vụ mạnh | Dùng `month`, `lag_12` (`build_features.py`) |
# | Lượng bán giảm từ 2019 | Dùng biến `post_2019`, `year` |
# | Nhiều SKU ít lịch sử | Một mô hình học chung từ mọi SKU |
# | Nhu cầu thất thường | Cộng tồn kho an toàn (`optimization.py`) |
# | Nhập không nhìn vào tồn hiện có | Chỉ đặt khi tồn xuống tới ROP |
#
# **Giới hạn cần nhớ**
# - Dữ liệu có dấu hiệu là **dữ liệu mô phỏng** (tỷ lệ 31% cố định, nhập luôn bám sát bán). Kết luận chỉ đúng trong phạm vi bộ dữ liệu này.
# - Dữ liệu không có thời gian chờ hàng, chi phí đặt hàng, chi phí lưu kho hay đơn vị tiền tệ. Các con số này trong `config.yaml` là giả định.
# - Ngưỡng "thừa" (3 tháng) và "chết" (12 tháng) là quy ước. Đổi ngưỡng thì tỷ lệ 91% cũng đổi.
#
# Bản tóm tắt ngắn: `scr/eda/EDA_findings.md`.

# %%
section("9. DỮ LIỆU DÙNG ĐỂ CHẤM ĐIỂM MÔ HÌNH")
test = grid[grid.ym >= pd.Period("2022-01", "M")]
print("Học: đến hết 2020 | Chọn mô hình: năm 2021 | Chấm điểm cuối: năm 2022")
print("Khi dự báo tháng nào, mô hình được học lại bằng mọi tháng trước tháng đó.")
print(f"Năm 2022 có {test.product_id.nunique():,} SKU còn bán")
print(f"Hình đã lưu: {sorted(p.name for p in FIG.glob('*.png'))}")
