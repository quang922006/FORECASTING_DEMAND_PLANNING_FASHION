# %% [markdown]
# # EDA – Dự báo tồn kho
# Nguồn: `raw_data/Data`. Grain chuẩn: (`product_id`, tháng).
# Biến mục tiêu: `inventory.units_sold`.
# Chạy từng cell trong VS Code (Run Cell) hoặc cả file: `python Process_Data/EDA.py`.
# Hình lưu tại `Process_Data/eda_figures/`.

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
DATA = HERE.parent / "raw_data" / "Data"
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
# ## 0. Tổng quan dữ liệu

# %%
section("0. TỔNG QUAN")
raw = {f.stem: pd.read_csv(f, low_memory=False) for f in sorted(DATA.glob("*.csv"))}
date_cols = {"customers": "signup_date", "inventory": "snapshot_date", "orders": "order_date",
             "promotions": "start_date", "returns": "return_date", "reviews": "review_date",
             "sales": "Date", "shipments": "ship_date", "web_traffic": "date"}
overview = pd.DataFrame([{
    "file": k, "rows": len(d), "cols": d.shape[1],
    "from": d[date_cols[k]].min() if k in date_cols else "",
    "to": d[date_cols[k]].max() if k in date_cols else "",
} for k, d in raw.items()])
print(overview.to_string(index=False))

inv, prod, orders, oi = raw["inventory"], raw["products"], raw["orders"], raw["order_items"]
ret, rev, promo, web, sales = raw["returns"], raw["reviews"], raw["promotions"], raw["web_traffic"], raw["sales"]

# Khóa: duy nhất và mồ côi
keys = {
    "products.product_id unique": prod.product_id.is_unique,
    "orders.order_id unique": orders.order_id.is_unique,
    "inventory (product_id, snapshot_date) unique": not inv.duplicated(["product_id", "snapshot_date"]).any(),
    "order_items.order_id ⊂ orders": oi.order_id.isin(orders.order_id).all(),
    "order_items.product_id ⊂ products": oi.product_id.isin(prod.product_id).all(),
    "inventory.product_id ⊂ products": inv.product_id.isin(prod.product_id).all(),
    "returns.order_id ⊂ orders": ret.order_id.isin(orders.order_id).all(),
    "reviews.order_id ⊂ orders": rev.order_id.isin(orders.order_id).all(),
}
for k, v in keys.items():
    print(f"{k:50s} {v}")

# %% [markdown]
# ## 1. Đối soát nguồn
# `inventory.units_sold` là biến mục tiêu. Mục này đo nó lệch bao nhiêu so với `order_items`,
# để biết phạm vi diễn giải kết quả.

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
    "tổng qty": rec[cand].sum(),
    "units_sold/qty (tổng)": inv.units_sold.sum() / rec[cand].sum(),
    "% dòng khớp đúng": [(rec.units_sold == rec[c]).mean() for c in cand],
    "corr": [rec.units_sold.corr(rec[c]) for c in cand],
}).round(3)
print("\nSo với từng trạng thái đơn:\n", match.to_string())

rec = rec.reset_index().merge(prod[["product_id", "category"]], on="product_id")
rec["ratio"] = rec.units_sold / rec.all_non_cancelled.replace(0, np.nan)
print("\nTỷ lệ units_sold / qty (không hủy) theo category:\n",
      rec.groupby("category").ratio.describe()[["count", "25%", "50%", "75%"]].round(3).to_string())
rec["year"] = rec.ym.dt.year
print("\nTheo năm:\n", rec.groupby("year").ratio.median().round(3).to_string())

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
s = rec.sample(min(20000, len(rec)), random_state=0)
ax[0].scatter(s.all_non_cancelled, s.units_sold, s=3, alpha=.3)
lim = s[["all_non_cancelled", "units_sold"]].quantile(.99).max()
ax[0].plot([0, lim], [0, lim], "r--", lw=1, label="y = x")
ax[0].set(xlim=(0, lim), ylim=(0, lim), xlabel="order_items qty (không hủy)", ylabel="inventory.units_sold",
          title="units_sold vs số lượng đặt (SKU-tháng)")
ax[0].legend()
rec.ratio.clip(upper=2).hist(bins=60, ax=ax[1])
ax[1].set(title="Phân bố tỷ lệ units_sold / qty", xlabel="tỷ lệ (cắt ở 2)")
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
# ## 2. Chất lượng dữ liệu

# %%
section("2. CHẤT LƯỢNG DỮ LIỆU")
q = pd.DataFrame({k: {"null cells": int(d.isna().sum().sum()), "dup rows": int(d.duplicated().sum())}
                  for k, d in raw.items()}).T
print(q.to_string())
print("\nCột có null:")
for k, d in raw.items():
    n = d.isna().mean()
    n = n[n > 0]
    if len(n):
        print(f"  {k}: " + ", ".join(f"{c}={v:.1%}" for c, v in n.items()))

num = ["stock_on_hand", "units_received", "units_sold", "stockout_days", "days_of_supply",
       "fill_rate", "sell_through_rate"]
print("\ninventory – mô tả:\n", inv[num].describe(percentiles=[.5, .9, .99]).T.round(2).to_string())

dim = pd.to_datetime(inv.snapshot_date).dt.days_in_month
checks = {
    "stockout_flag = 1": (inv.stockout_flag == 1).mean(),
    "overstock_flag = 1": (inv.overstock_flag == 1).mean(),
    "stockout & overstock cùng = 1": ((inv.stockout_flag == 1) & (inv.overstock_flag == 1)).mean(),
    "reorder_flag = 1": (inv.reorder_flag == 1).mean(),
    "stockout_days > 0": (inv.stockout_days > 0).mean(),
    "stockout_flag == (stockout_days > 0)": (inv.stockout_flag == (inv.stockout_days > 0)).mean(),
    "fill_rate ≈ 1 − stockout_days/ngày": np.isclose(inv.fill_rate, 1 - inv.stockout_days / dim, atol=1e-3).mean(),
    "stock_on_hand = 0": (inv.stock_on_hand == 0).mean(),
    "days_of_supply > 365": (inv.days_of_supply > 365).mean(),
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
np.log10(inv.units_sold).hist(bins=50, ax=ax[0]); ax[0].set(title="log10(units_sold)")
np.log10(inv.days_of_supply).hist(bins=50, ax=ax[1]); ax[1].set(title="log10(days_of_supply)")
inv.fill_rate.hist(bins=50, ax=ax[2]); ax[2].set(title="fill_rate")
save(fig, "2_distributions")

# %% [markdown]
# ## 3. Vòng đời SKU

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
print(f"\nTổng tháng khuyết (trong khoảng first→last): {life.gaps.sum():,} | "
      f"SKU có ít nhất 1 khuyết: {(life.gaps > 0).mean():.1%}")
print(f"SKU kết thúc trước {end}: {(life['last'] < end).mean():.1%}")
print(f"SKU có < 12 tháng dữ liệu: {(life.n_rows < 12).mean():.1%} | < 24: {(life.n_rows < 24).mean():.1%}")

# Tháng khuyết có thật sự không bán?
oi_m = oi[oi.order_status != "cancelled"].groupby(["product_id", "ym"]).quantity.sum()
has_inv = pd.MultiIndex.from_frame(inv[["product_id", "ym"]])
print(f"SKU-tháng có đơn nhưng không có dòng inventory: {(~oi_m.index.isin(has_inv)).mean():.1%}")

# Không bán N tháng cuối -> coi là ngừng: thời gian im lặng trước khi quay lại
gap_len = inv.groupby("product_id").ym.diff().dropna().apply(lambda x: x.n) - 1
gap_len = gap_len[gap_len > 0]
print("\nĐộ dài khoảng khuyết (tháng):\n", gap_len.describe(percentiles=[.5, .9, .95, .99]).round(1).to_string())

fig, ax = plt.subplots(1, 3, figsize=(14, 3.6))
life.n_rows.hist(bins=40, ax=ax[0]); ax[0].set(title="Số tháng có dữ liệu / SKU")
life["first"].dt.year.value_counts().sort_index().plot.bar(ax=ax[1], title="SKU ra mắt theo năm")
life["last"].dt.year.value_counts().sort_index().plot.bar(ax=ax[2], title="SKU tháng cuối theo năm")
save(fig, "3_lifecycle")

# %% [markdown]
# ## 4. Mẫu hình nhu cầu
# Dựng lưới tháng liên tục từ tháng đầu đến tháng cuối của từng SKU (không kéo đến 2022-12),
# tháng khuyết điền `units_sold = 0`.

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
print(f"Lưới: {len(grid):,} dòng | tỷ lệ units_sold = 0: {(grid.units_sold == 0).mean():.1%}")

monthly = grid.groupby(["ym", "category"]).units_sold.sum().unstack(fill_value=0)
total = monthly.sum(axis=1)
fig, ax = plt.subplots(2, 1, figsize=(13, 7))
monthly.plot(ax=ax[0], lw=1, title="units_sold theo tháng – category")
active = grid.groupby("ym").product_id.nunique()
ax2 = ax[1].twinx()
total.plot(ax=ax[1], color="C0", label="tổng units_sold")
active.plot(ax=ax2, color="C1", ls="--", label="số SKU hoạt động")
ax[1].set_title("Tổng units_sold và số SKU hoạt động")
ax[1].legend(loc="upper left"); ax2.legend(loc="upper right")
save(fig, "4_trend")

# Mùa vụ: chỉ số theo tháng trong năm (bình quân trên mỗi SKU hoạt động, chuẩn hóa = 1)
per_sku = (total / active).to_frame("u")
per_sku["month"] = per_sku.index.month
per_sku["year"] = per_sku.index.year
season = per_sku.groupby("month").u.mean() / per_sku.u.mean()
print("\nChỉ số mùa vụ (units_sold / SKU hoạt động, TB = 1):\n", season.round(2).to_string())
heat = per_sku.pivot_table(index="year", columns="month", values="u")
fig, ax = plt.subplots(1, 2, figsize=(14, 4))
season.plot.bar(ax=ax[0], title="Chỉ số mùa vụ theo tháng")
ax[0].axhline(1, color="r", lw=.8)
im = ax[1].imshow(heat, aspect="auto", cmap="viridis")
ax[1].set(xticks=range(12), xticklabels=range(1, 13), yticks=range(len(heat)), yticklabels=heat.index,
          title="units_sold / SKU hoạt động: năm × tháng")
fig.colorbar(im, ax=ax[1])
save(fig, "4_seasonality")

# Tự tương quan của chuỗi tổng (bình quân / SKU)
ac = {lag: per_sku.u.autocorr(lag) for lag in [1, 2, 3, 6, 12, 24]}
print("\nTự tương quan chuỗi tổng / SKU:", {k: round(float(v), 2) for k, v in ac.items()})
# Tự tương quan trong từng SKU (trung vị)
g = grid.groupby("product_id").units_sold
sku_ac = {lag: (grid.units_sold.groupby(grid.product_id).transform(lambda s: s.shift(lag)))
          for lag in [1, 3, 12]}
print("Tương quan units_sold với lag trong SKU (gộp):",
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
print("\nPhân loại ADI/CV²:\n", sb["class"].value_counts().to_string())

# ABC
abc = grid.groupby("product_id").units_sold.sum().sort_values(ascending=False)
cum = abc.cumsum() / abc.sum()
abc_cls = pd.cut(cum, [0, .8, .95, 1], labels=list("ABC"))
print("\nABC (80/15/5 theo units_sold):\n", abc_cls.value_counts().sort_index().to_string())
print(f"Top 20% SKU chiếm {abc.head(int(len(abc) * .2)).sum() / abc.sum():.1%} units_sold")

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
for c, d in sb.dropna().groupby("class"):
    ax[0].scatter(d.ADI, d.CV2, s=6, label=f"{c} ({len(d)})")
ax[0].axvline(1.32, color="k", lw=.7); ax[0].axhline(.49, color="k", lw=.7)
ax[0].set(xscale="log", xlabel="ADI", ylabel="CV²", title="Phân loại nhu cầu ADI/CV²"); ax[0].legend(fontsize=8)
ax[1].plot(np.arange(1, len(cum) + 1) / len(cum), cum.values)
ax[1].set(xlabel="% SKU", ylabel="% units_sold lũy kế", title="Đường Pareto")
save(fig, "4_demand_class")

print("\nTheo segment:\n", grid.groupby("segment").units_sold.agg(["sum", "mean"]).round(2).to_string())

# %% [markdown]
# ## 5. Động thái tồn kho

# %%
section("5. ĐỘNG THÁI TỒN KHO")
flows = grid.groupby("ym")[["units_sold", "units_received", "stock_on_hand"]].sum()
fig, ax = plt.subplots(1, 2, figsize=(14, 4))
flows[["units_sold", "units_received"]].plot(ax=ax[0], lw=1, title="Nhập vs bán theo tháng")
flows.stock_on_hand.plot(ax=ax[1], title="Tổng tồn kho cuối tháng (SKU hoạt động)")
save(fig, "5_flows")

obs = grid[grid.observed]
print(f"Tỷ lệ tháng có nhập (trong tháng có dữ liệu): {(obs.units_received > 0).mean():.1%}")
print(f"Tỷ lệ tháng có nhập (trên lưới): {(grid.units_received > 0).mean():.1%}")
r = obs.units_received / obs.units_sold
print("units_received / units_sold:\n", r.describe(percentiles=[.1, .5, .9]).round(2).to_string())
print(f"corr(units_received, units_sold) cùng tháng: {obs.units_received.corr(obs.units_sold):.3f}")
lagged = grid.groupby("product_id").units_sold.shift(1)
print(f"corr(units_received, units_sold tháng trước): {grid.units_received.corr(lagged):.3f}")

turn = grid.groupby("category").apply(
    lambda d: pd.Series({"units_sold": d.units_sold.sum(), "avg_stock": d.stock_on_hand.mean(),
                         "turnover/năm": d.units_sold.sum() / d.stock_on_hand.sum() * 12,
                         "stockout_rate": (d.stockout_days > 0).mean()}), include_groups=False)
print("\nVòng quay và stockout theo category:\n", turn.round(2).to_string())

obs = obs.assign(stock_q=pd.qcut(obs.stock_on_hand, 5, duplicates="drop"))
print("\nTỷ lệ stockout theo nhóm tồn kho:\n",
      obs.groupby("stock_q", observed=True).stockout_days.agg(lambda s: (s > 0).mean()).round(3).to_string())

# %% [markdown]
# ## 6. Khuyến mãi và giá

# %%
section("6. KHUYẾN MÃI VÀ GIÁ")
promo["start_date"] = pd.to_datetime(promo.start_date)
promo["end_date"] = pd.to_datetime(promo.end_date)
print(promo[["promo_type", "promo_channel", "stackable_flag"]].apply(lambda s: s.value_counts().to_dict()).to_string())
print("applicable_category:", promo.applicable_category.fillna("(toàn sàn)").value_counts().to_dict())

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
up["uplift"] = up[True] / up[False] - 1
print("\nunits_sold TB/SKU-tháng có vs không khuyến mãi:\n", up.round(3).to_string())

# Uplift trong cùng SKU (loại khác biệt giữa SKU)
dm = grid.units_sold / grid.groupby("product_id").units_sold.transform("mean")
print(f"Trong cùng SKU: tháng có KM / không KM = {dm[grid.has_promo].mean() / dm[~grid.has_promo].mean():.3f}")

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
print(f"\nĐộ co giãn giá trong SKU (≥12 tháng, {e.product_id.nunique()} SKU): {np.polyfit(e.lp, e.lq, 1)[0]:.3f}")

fig, ax = plt.subplots(1, 2, figsize=(13, 4))
up.drop(columns="uplift").plot.bar(ax=ax[0], title="units_sold TB: không KM vs có KM")
pdays.pivot_table(index="ym", columns="category", values="promo_days").fillna(0).sum(axis=1) \
    .plot(ax=ax[1], title="Tổng ngày-KM × category theo tháng")
save(fig, "6_promo")

# %% [markdown]
# ## 7. Bảng phụ: hoàn trả, đánh giá, web traffic, kênh bán

# %%
section("7. BẢNG PHỤ")
ret = ret.merge(orders[["order_id", "order_date", "ym"]], on="order_id").merge(prod[["product_id", "category"]], on="product_id")
lag_days = (pd.to_datetime(ret.return_date) - pd.to_datetime(ret.order_date)).dt.days
print("Trễ hoàn trả (ngày):", lag_days.describe()[["min", "50%", "mean", "max"]].round(1).to_dict())
rr = (ret.groupby("category").return_quantity.sum() / nc.groupby("category").quantity.sum()).rename("return_rate")
print("\nTỷ lệ hoàn trả (return_qty / qty không hủy) theo category:\n", rr.round(3).to_string())
print("\nLý do:\n", ret.return_reason.value_counts(normalize=True).round(3).to_string())

# Hoàn trả tháng trước vs units_sold tháng này (gom theo tháng đặt đơn)
rm = ret.groupby(["product_id", "ym"]).return_quantity.sum().rename("ret_q").reset_index()
grid = grid.merge(rm, on=["product_id", "ym"], how="left")
grid["ret_q"] = grid.ret_q.fillna(0)

rev["ym"] = pd.PeriodIndex(rev.review_date, freq="M")
print("\nPhân bố rating:\n", rev.rating.value_counts(normalize=True).sort_index().round(3).to_string())
rvm = rev.groupby(["product_id", "ym"]).rating.agg(rating_mean="mean", n_reviews="size").reset_index()
grid = grid.merge(rvm, on=["product_id", "ym"], how="left")

web["ym"] = pd.PeriodIndex(web.date, freq="M")
print(f"\nweb_traffic: {web.date.min()} → {web.date.max()}, nguồn: {web.traffic_source.value_counts().to_dict()}")
wm = web.groupby("ym")[["sessions", "unique_visitors", "page_views"]].sum()
wj = wm.join(total.rename("units_sold"), how="inner")
print("corr(sessions tháng t−k, units_sold tháng t):",
      {k: round(float(wj.units_sold.corr(wj.sessions.shift(k))), 3) for k in [0, 1, 2, 3]})
grid = grid.merge(wm.sessions.reset_index(), on="ym", how="left")

print("\nCơ cấu device_type:", orders.device_type.value_counts(normalize=True).round(3).to_dict())
print("Cơ cấu order_source:", orders.order_source.value_counts(normalize=True).round(3).to_dict())
print("order_status:", orders.order_status.value_counts(normalize=True).round(3).to_dict())

# %% [markdown]
# ## 8. Tương quan và chọn biến
# Mọi biến quá khứ đã dịch ≥ 1 tháng. Biến tương lai đã biết: tháng, khuyến mãi, thuộc tính sản phẩm.

# %%
section("8. TƯƠNG QUAN VỚI units_sold THÁNG t")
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
print(pd.DataFrame({"spearman với y": corr.y.drop("y"), "độ phủ": cov.drop("y")})
      .sort_values("spearman với y", key=abs, ascending=False).round(3).to_string())

high = corr.drop("y").drop(columns="y").abs().stack()
high = high[(high > .9) & (high.index.get_level_values(0) < high.index.get_level_values(1))]
print("\nCặp biến tương quan > 0.9 (đa cộng tuyến):\n", high.round(3).to_string() if len(high) else "  (không có)")

fig, ax = plt.subplots(figsize=(11, 9))
im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set(xticks=range(len(corr)), yticks=range(len(corr)))
ax.set_xticklabels(corr.columns, rotation=90, fontsize=8)
ax.set_yticklabels(corr.columns, fontsize=8)
fig.colorbar(im, ax=ax)
ax.set_title("Tương quan Spearman")
save(fig, "8_correlation")

print("\nunits_sold TB theo thuộc tính tĩnh:")
for c in ["category", "segment", "size", "color"]:
    print(f"  {c}:", grid.groupby(c).units_sold.mean().round(2).sort_values(ascending=False).to_dict())

# %% [markdown]
# ## 9. Kết luận
# Xem `Process_Data/EDA_findings.md` để đọc phần tóm tắt phát hiện và quyết định.

# %%
section("9. THIẾT KẾ ĐÁNH GIÁ GỢI Ý")
print(f"Lưới {grid.ym.min()} → {grid.ym.max()}. Gợi ý: train ≤ 2021-12, test 2022-01 → 2022-12.")
print(f"Dòng test: {(grid.ym >= pd.Period('2022-01', 'M')).sum():,} | SKU có trong test: "
      f"{grid.loc[grid.ym >= pd.Period('2022-01', 'M'), 'product_id'].nunique():,}")
print(f"Hình đã lưu: {sorted(p.name for p in FIG.glob('*.png'))}")
