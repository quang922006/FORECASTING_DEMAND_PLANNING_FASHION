# %% [markdown]
# # Mô hình dự báo `units_sold` và tồn kho
# Grain: (`product_id`, tháng). Tầm dự báo: 1 tháng tới.
# Kiểm định rolling-origin – mỗi tháng m huấn luyện lại trên dữ liệu < m rồi dự báo m:
# - Validation 2021: chọn mô hình, hiệu chỉnh khoảng dự báo.
# - Test 2022: chỉ chấm điểm mô hình đã chọn, không dùng để chọn gì.
# Chạy: `python Process_Data/models.py` hoặc từng cell trong VS Code.
# Kết quả: `Process_Data/model_outputs/`.

# %%
import sys
import time
from pathlib import Path

import matplotlib
INTERACTIVE = "ipykernel" in sys.modules
if not INTERACTIVE:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance

HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
DATA = HERE.parent / "raw_data" / "Data"
OUT = HERE / "model_outputs"
OUT.mkdir(exist_ok=True)
pd.set_option("display.width", 200, "display.max_columns", 40)

VAL_START, VAL_END = pd.Period("2021-01", "M"), pd.Period("2021-12", "M")
TEST_START, TEST_END = pd.Period("2022-01", "M"), pd.Period("2022-12", "M")
FORECAST_MONTH = TEST_END + 1   # tháng tương lai cần dự báo thật
ACTIVE_WINDOW = 12   # SKU được dự báo nếu đã bán trong 12 tháng trước (EDA: p95 khoảng khuyết = 12)
BREAK = pd.Period("2019-01", "M")   # gãy cấu trúc từ EDA


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.png", dpi=110)
    plt.show() if INTERACTIVE else plt.close(fig)


# %% [markdown]
# ## 1. Dựng lưới tháng
# Mỗi SKU chạy từ tháng đầu đến FORECAST_MONTH (2023-01). Tháng không có dòng inventory: bán = nhập = 0, tồn giữ nguyên.
# Dòng FORECAST_MONTH chưa biết lượng bán (NaN) – chỉ dùng để tạo đặc trưng cho dự báo tháng tới.
# **Chống rò rỉ:** dòng chỉ được dự báo nếu SKU đã bán trong `ACTIVE_WINDOW` tháng trước – điều kiện chỉ dùng quá khứ.
# Không dùng "tháng cuối của SKU" vì đó là thông tin tương lai.

# %%
inv = pd.read_csv(DATA / "inventory.csv",
                  usecols=["snapshot_date", "product_id", "stock_on_hand", "units_received", "units_sold"])
inv["ym"] = pd.PeriodIndex(inv.snapshot_date, freq="M")
prod = pd.read_csv(DATA / "products.csv")

first = inv.groupby("product_id").ym.min()
grid = pd.concat([pd.DataFrame({"product_id": pid, "ym": pd.period_range(f, FORECAST_MONTH, freq="M")})
                  for pid, f in first.items()], ignore_index=True)
grid = grid.merge(inv.drop(columns="snapshot_date"), on=["product_id", "ym"], how="left")
grid["observed"] = grid.units_sold.notna()
grid[["units_sold", "units_received"]] = grid[["units_sold", "units_received"]].fillna(0)
grid.loc[grid.ym == FORECAST_MONTH, ["units_sold", "units_received"]] = np.nan   # tương lai: chưa biết
grid["stock_on_hand"] = grid.groupby("product_id").stock_on_hand.ffill()
grid = grid.merge(prod[["product_id", "category", "segment", "size", "color", "price", "cogs"]], on="product_id")
grid = grid.sort_values(["product_id", "ym"]).reset_index(drop=True)
g = grid.groupby("product_id")

ordn = grid.ym.apply(lambda p: p.ordinal)
last_sale_prev = ordn.where(grid.units_sold > 0).groupby(grid.product_id).transform(lambda s: s.ffill().shift(1))
grid["months_since_sale"] = ordn - last_sale_prev
grid["eligible"] = grid.months_since_sale <= ACTIVE_WINDOW

cold = (grid.months_since_sale.isna()) & (grid.units_sold > 0)
missed = (grid.months_since_sale > ACTIVE_WINDOW) & (grid.units_sold > 0)
print(f"Lưới: {len(grid):,} dòng | đủ điều kiện dự báo: {grid.eligible.sum():,}")
print(f"Bán ở tháng ra mắt (cold start, không dự báo): {cold.sum():,} dòng, "
      f"{grid.loc[cold, 'units_sold'].sum() / grid.units_sold.sum():.2%} lượng bán")
print(f"Bán sau > {ACTIVE_WINDOW} tháng im lặng (bị bỏ sót): {missed.sum():,} dòng, "
      f"{grid.loc[missed, 'units_sold'].sum() / grid.units_sold.sum():.2%} lượng bán")

# %% [markdown]
# ## 2. Đặc trưng
# Mọi đặc trưng quá khứ dịch ≥ 1 tháng. Nhóm ABC/ADI-CV² tính trên dữ liệu < 2021-01 (trước validation).

# %%
s = g.units_sold.shift(1)
sg = s.groupby(grid.product_id)


def roll(w, fn, minp=1):
    return sg.rolling(w, min_periods=minp).agg(fn).reset_index(level=0, drop=True)


F = pd.DataFrame(index=grid.index)
for k in [1, 2, 3, 6, 12]:
    F[f"lag_{k}"] = g.units_sold.shift(k)
F["rolling_mean_3"] = roll(3, "mean")
F["rolling_mean_6"] = roll(6, "mean")
F["rolling_mean_12"] = roll(12, "mean")
F["rolling_std_6"] = roll(6, "std", 2)
F["ewm_03"] = sg.transform(lambda x: x.ewm(alpha=.3).mean())
F["zero_share_6"] = (s == 0).astype(float).where(s.notna()).groupby(grid.product_id) \
    .rolling(6, min_periods=1).mean().reset_index(level=0, drop=True)
F["months_since_sale"] = grid.months_since_sale
F["month"] = grid.ym.dt.month.astype("category")
F["year"] = grid.ym.dt.year
F["post_2019"] = (grid.ym >= BREAK).astype(int)
F["age_months"] = g.cumcount()
F["is_new"] = (F.age_months < 6).astype(int)
F["price"] = grid.price
F["margin"] = (grid.price - grid.cogs) / grid.price
for c in ["category", "segment", "size", "color"]:
    F[c] = grid[c].astype("category")

# Tín hiệu category: bán TB/SKU đủ điều kiện, dịch theo lịch
C = grid[grid.eligible].groupby(["ym", "category"]).units_sold.mean().unstack()
C = C.reindex(pd.period_range(C.index.min(), FORECAST_MONTH, freq="M"))
cat_feats = {"cat_lag_1": C.shift(1), "cat_lag_12": C.shift(12), "cat_rm_3": C.shift(1).rolling(3, min_periods=1).mean()}
for name, tbl in cat_feats.items():
    long = tbl.stack().rename(name).reset_index().rename(columns={"level_0": "ym"})
    F[name] = grid[["ym", "category"]].merge(long, on=["ym", "category"], how="left")[name].values

# Nhóm SKU – chỉ dùng dữ liệu trước validation, để cả validation lẫn test không rò rỉ
hist = grid[(grid.ym < VAL_START) & (grid.months_since_sale.notna() | (grid.units_sold > 0))]


def adi_cv2(x):
    nz = x[x > 0]
    if len(nz) < 2:
        return "few_data"
    adi, cv2 = len(x) / len(nz), (nz.std() / nz.mean()) ** 2
    return {(True, True): "smooth", (True, False): "erratic",
            (False, True): "intermittent", (False, False): "lumpy"}[(adi < 1.32, cv2 < .49)]


sku_cls = hist.groupby("product_id").units_sold.apply(adi_cv2)
tot = hist.groupby("product_id").units_sold.sum().sort_values(ascending=False)
abc = pd.cut(tot.cumsum() / tot.sum(), [-1, .8, .95, 1.01], labels=list("ABC")).astype(str)
grid["adi_class"] = grid.product_id.map(sku_cls).fillna("new")
grid["abc"] = grid.product_id.map(abc).fillna("new")
F["adi_class"] = grid.adi_class.astype("category")
F["abc"] = grid.abc.astype("category")
print("Đặc trưng:", list(F.columns))
print("Nhóm ADI/CV² (SKU):", sku_cls.value_counts().to_dict())

# %% [markdown]
# ## 3. Baseline: naive, MA3, seasonal naive, SBA (Croston hiệu chỉnh)

# %%
def sba(y, a=0.1):
    """Dự báo 1 bước của Syntetos–Boylan: out[i] chỉ dùng y[:i]."""
    out = np.full(len(y), np.nan)
    z = p = None
    q = 1
    for i, v in enumerate(y):
        if z is not None:
            out[i] = (1 - a / 2) * z / p
        if v > 0:
            if z is None:
                z, p = v, q
            else:
                z, p = z + a * (v - z), p + a * (q - p)
            q = 1
        else:
            q += 1
    return out


grid["sba"] = np.concatenate([sba(x.to_numpy()) for _, x in g.units_sold])
# self-check: chuỗi [0, 4, 0, 4] -> sau lần bán đầu dự báo = (1-0.05)*4/2
assert np.isclose(sba(np.array([0, 4, 0, 0.]))[2], 0.95 * 4 / 2)

ma3 = F.rolling_mean_3.fillna(0)
base = {
    "naive (lag_1)": F.lag_1.fillna(0),
    "MA3": ma3,
    "seasonal naive (lag_12)": F.lag_12.fillna(ma3),
    "SBA": grid.sba.fillna(ma3),
}

# %% [markdown]
# ## 4. Gradient boosting toàn cục (HistGradientBoosting, loss Poisson)
# Hai biến thể: huấn luyện trên toàn bộ lịch sử, và chỉ từ 2019 (sau gãy cấu trúc).

# %%
def make_model():
    return HistGradientBoostingRegressor(loss="poisson", learning_rate=0.05, max_iter=400, max_leaf_nodes=31,
                                         min_samples_leaf=40, l2_regularization=1.0, random_state=0)


HGB_VARIANTS = {"HGB full": None, "HGB from 2019": BREAK}   # None = toàn bộ lịch sử


def run_backtest(start, end, label):
    """Rolling-origin: mỗi tháng m trong [start, end] huấn luyện trên dữ liệu < m, dự báo m."""
    rows = grid.eligible & (grid.ym >= start) & (grid.ym <= end)
    out = grid[rows].copy()
    for name, v in base.items():
        out[name] = v[rows].clip(lower=0)
    models_last = {}
    t0 = time.time()
    for m in pd.period_range(start, end, freq="M"):
        te = grid.eligible & (grid.ym == m)
        for name, since in HGB_VARIANTS.items():
            tr = grid.eligible & (grid.ym < m) & (grid.ym >= (since or grid.ym.min()))
            mdl = make_model().fit(F[tr], grid.units_sold[tr])
            out.loc[te[te].index, name] = np.clip(mdl.predict(F[te]), 0, None)
            models_last[name] = mdl
    print(f"{label} {start}→{end}: {len(out):,} dòng, {out.product_id.nunique()} SKU ({time.time() - t0:.0f}s)")
    return out, models_last, te


val, _, _ = run_backtest(VAL_START, VAL_END, "Validation")
test, last_models, last_te = run_backtest(TEST_START, TEST_END, "Test")

# %% [markdown]
# ## 5. Chọn mô hình trên validation 2021, chấm điểm trên test 2022

# %%
def metrics(d, cols):
    y = d.units_sold
    return pd.DataFrame({c: {"WAPE": (d[c] - y).abs().sum() / y.sum(),
                             "Bias": (d[c] - y).sum() / y.sum(),
                             "MAE": (d[c] - y).abs().mean()} for c in cols}).T


# Biến thể HGB chọn trên validation; hybrid/avg dựng từ biến thể đó cho cả hai tập
best_hgb = min(HGB_VARIANTS, key=lambda k: (val[k] - val.units_sold).abs().sum())
for d in (val, test):
    inter = d.adi_class.isin(["intermittent", "lumpy"])
    d["Hybrid (HGB / SBA cho intermittent+lumpy)"] = np.where(inter, d["SBA"], d[best_hgb])
    d["Avg (HGB + SBA)"] = (d[best_hgb] + d["SBA"]) / 2
MODELS = list(base) + list(HGB_VARIANTS) + ["Hybrid (HGB / SBA cho intermittent+lumpy)", "Avg (HGB + SBA)"]

val_m = metrics(val, MODELS).sort_values("WAPE")
CHOSEN = val_m.index[0]
print(f"Validation 2021: {len(val):,} dòng, tổng bán {val.units_sold.sum():,.0f}")
print("\nValidation (sắp theo WAPE) – dùng để CHỌN:\n", val_m.round(3).to_string())
print(f"\n=> Mô hình chọn: {CHOSEN} (biến thể HGB tốt nhất: {best_hgb})")
val_m.to_csv(OUT / "metrics_validation.csv")

overall = metrics(test, MODELS).loc[val_m.index]   # giữ thứ tự xếp hạng của validation
overall["chọn trên validation"] = overall.index == CHOSEN
print(f"\nTest 2022: {len(test):,} dòng, {test.product_id.nunique()} SKU, tổng bán {test.units_sold.sum():,.0f}")
print(f"Kết quả chính thức – {CHOSEN}: WAPE {overall.loc[CHOSEN, 'WAPE']:.3f}, bias {overall.loc[CHOSEN, 'Bias']:+.3f}")
print("\nTest – mọi mô hình (thứ tự theo validation, chỉ để tham khảo):\n", overall.round(3).to_string())
overall.to_csv(OUT / "metrics_overall.csv")

wape = lambda d, c: (d[c] - d.units_sold).abs().sum() / max(d.units_sold.sum(), 1e-9)
by = {}
for col in ["abc", "adi_class", "category"]:
    t = test.groupby(col).apply(lambda d: pd.Series({c: wape(d, c) for c in MODELS} | {"n": len(d), "sold": d.units_sold.sum()}),
                                include_groups=False)
    by[col] = t
    print(f"\nWAPE theo {col}:\n", t.round(3).to_string())
pd.concat(by, names=["group", "value"]).to_csv(OUT / "metrics_by_group.csv")

monthly = test.groupby("ym")[["units_sold"] + MODELS].sum()
print("\nTổng theo tháng 2022:\n", monthly.round(0).to_string())

fig, ax = plt.subplots(1, 2, figsize=(14, 4.2))
monthly.index = monthly.index.to_timestamp()
monthly["units_sold"].plot(ax=ax[0], color="k", lw=2.5, label="Thực tế")
for c in ["seasonal naive (lag_12)", "SBA", best_hgb, "Hybrid (HGB / SBA cho intermittent+lumpy)"]:
    monthly[c].plot(ax=ax[0], lw=1.2, label=c)
ax[0].set(title="Tổng units_sold 2022: thực tế vs dự báo"); ax[0].legend(fontsize=8)
pd.DataFrame({"Validation 2021": val_m.WAPE, "Test 2022": overall.WAPE}).sort_values("Test 2022") \
    .plot.barh(ax=ax[1], title="WAPE: validation 2021 vs test 2022 (thấp hơn = tốt hơn)")
save(fig, "forecast_2022")

# %% [markdown]
# ## 6. Dự báo tồn kho
# `tồn[t] = tồn[t-1] + (k − 1) × bán_dự_báo[t]`, k = tổng nhập / tổng bán trên dữ liệu train.
# So với baseline "tồn không đổi" (sàn) và "oracle" (biết lượng bán thật – trần đạt được với k cố định).

# %%
tr_inv = grid[grid.observed & (grid.ym < TEST_START)]
k = tr_inv.units_received.sum() / tr_inv.units_sold.sum()
test["stock_prev"] = grid.groupby("product_id").stock_on_hand.shift(1)[test.index]
test = test[test.stock_prev.notna()]
test["d_actual"] = test.stock_on_hand - test.stock_prev
print(f"k (nhập/bán, train) = {k:.4f}")
rows = {}
for c in ["tồn không đổi", "oracle (bán thật)"] + MODELS:
    d_pred = 0 if c == "tồn không đổi" else (k - 1) * test["units_sold" if c.startswith("oracle") else c]
    stock_pred = test.stock_prev + d_pred
    rows[c] = {"WAPE tồn": (stock_pred - test.stock_on_hand).abs().sum() / test.stock_on_hand.sum(),
               "WAPE Δtồn": (test.stock_prev + d_pred - test.stock_on_hand).abs().sum() / test.d_actual.abs().sum(),
               "Bias Δtồn": (d_pred - test.d_actual).sum() / test.d_actual.sum()}
stock_m = pd.DataFrame(rows).T.sort_values("WAPE Δtồn")
print("\nĐánh giá tồn kho 2022:\n", stock_m.round(4).to_string())
stock_m.to_csv(OUT / "metrics_stock.csv")

# %% [markdown]
# ## 7. Độ quan trọng đặc trưng (permutation, mô hình tháng cuối)

# %%
Xl, yl = F[last_te], grid.units_sold[last_te]
pi = permutation_importance(last_models[best_hgb], Xl, yl, n_repeats=5, random_state=0,
                            scoring="neg_mean_absolute_error")
imp = pd.Series(pi.importances_mean, index=F.columns).sort_values(ascending=False)
print("Giảm MAE khi xáo trộn từng đặc trưng (cao = quan trọng):\n", imp.round(3).to_string())
fig, ax = plt.subplots(figsize=(7, 7))
imp.sort_values().plot.barh(ax=ax, title=f"Permutation importance – {best_hgb.replace('HGB', 'mô hình')} tháng {TEST_END}")
save(fig, "feature_importance")

test[["product_id", "ym", "category", "abc", "adi_class", "units_sold", "stock_on_hand", "stock_prev"] + MODELS] \
    .to_csv(OUT / "predictions_2022.csv", index=False)
print("\nĐã lưu:", sorted(p.name for p in OUT.iterdir()))

# %% [markdown]
# ## 8. Dự báo tháng tới (2023-01) – kết quả để dùng
# Huấn luyện lại biến thể HGB chọn trên validation, trên toàn bộ dữ liệu đến 2022-12.
# Khoảng dự báo: hiệu chỉnh trên validation 2021, kiểm tra độ phủ trên test 2022, rồi dùng sai số cả 2 năm cho dự báo thật:
# P10 (khả năng ~10% bán thấp hơn mức này) và P90 (khả năng ~10% bán cao hơn mức này).
# Kết quả: `model_outputs/forecast_2023_01.csv` – mỗi SKU một dòng, mở bằng Excel.

# %%
since = HGB_VARIANTS[best_hgb] or grid.ym.min()
tr = grid.eligible & (grid.ym <= TEST_END) & (grid.ym >= since)
fc = grid.eligible & (grid.ym == FORECAST_MONTH)
X_tr, y_tr = F[tr], grid.units_sold[tr]
point_model = make_model().fit(X_tr, y_tr)
Xf = F[fc]
p = point_model.predict(Xf)

# Khoảng dự báo: phân vị 10%/90% của sai số thật (bán − dự báo), theo 10 nhóm độ lớn dự báo.
# (Quantile loss của sklearn HGB hội tụ quá chậm – P10 ra ≈ 0 kể cả SKU bán ~100/tháng – nên không dùng.)
def fit_interval(pred, err):
    edges = np.unique(np.quantile(pred, np.linspace(0, 1, 11)))
    b = np.clip(np.digitize(pred, edges[1:-1]), 0, len(edges) - 2)
    return edges, pd.Series(err).groupby(b).quantile(.1), pd.Series(err).groupby(b).quantile(.9)


def apply_interval(pred, edges, q10, q90):
    b = np.clip(np.digitize(pred, edges[1:-1]), 0, len(edges) - 2)
    return q10.reindex(b).to_numpy(), q90.reindex(b).to_numpy()


def resid(d):
    return d[best_hgb].to_numpy(), (d.units_sold - d[best_hgb]).to_numpy()


iv = fit_interval(*resid(val))
t_pred, t_err = resid(test)
l10, l90 = apply_interval(t_pred, *iv)
print(f"Độ phủ P10–P90 trên test 2022 (hiệu chỉnh trên validation 2021): {((t_err >= l10) & (t_err <= l90)).mean():.1%} "
      f"(mục tiêu 80%)")
both = [np.concatenate(x) for x in zip(resid(val), resid(test))]
e10, e90 = apply_interval(p, *fit_interval(*both))
lo = np.clip(p + e10, 0, None)
hi = p + e90
stock = grid.stock_on_hand[fc].to_numpy()

fcst = pd.DataFrame({
    "product_id": grid.product_id[fc].to_numpy(),
    "category": grid.category[fc].to_numpy(),
    "segment": grid.segment[fc].to_numpy(),
    "size": grid["size"][fc].to_numpy(),
    "color": grid.color[fc].to_numpy(),
    "nhóm ABC": grid.abc[fc].to_numpy(),
    f"bán {TEST_END} (tháng trước)": F.lag_1[fc].to_numpy(),
    f"bán {FORECAST_MONTH - 12} (cùng kỳ)": F.lag_12[fc].to_numpy(),
    f"DỰ BÁO bán {FORECAST_MONTH}": p.round(1),
    "dự báo thấp (P10)": lo.round(1),
    "dự báo cao (P90)": hi.round(1),
    f"tồn cuối {TEST_END}": stock,
    f"tồn dự kiến cuối {FORECAST_MONTH}": (stock + (k - 1) * p).round(0),
    "số tháng tồn đủ bán": (stock / np.where(p > 0.5, p, np.nan)).round(1),
}).merge(prod[["product_id", "product_name"]], on="product_id", how="left")
fcst.insert(1, "product_name", fcst.pop("product_name"))
fcst = fcst.sort_values(f"DỰ BÁO bán {FORECAST_MONTH}", ascending=False)
fcst.to_csv(OUT / f"forecast_{FORECAST_MONTH}.csv".replace("-", "_"), index=False, encoding="utf-8-sig")

col = f"DỰ BÁO bán {FORECAST_MONTH}"
print(f"Dự báo {FORECAST_MONTH}: {len(fcst)} SKU | tổng {fcst[col].sum():,.0f} đơn vị "
      f"(bán {TEST_END}: {fcst[f'bán {TEST_END} (tháng trước)'].sum():,.0f}, "
      f"cùng kỳ {FORECAST_MONTH - 12}: {fcst[f'bán {FORECAST_MONTH - 12} (cùng kỳ)'].sum():,.0f})")
print("\nTheo category:\n", fcst.groupby("category")[[col, "dự báo thấp (P10)", "dự báo cao (P90)"]].sum()
      .round(0).to_string())
print("(Tổng các P10/P90 của từng SKU – không phải khoảng tin cậy của tổng.)")
print("\nTop 15 SKU bán nhiều nhất:\n", fcst.head(15).drop(columns=["segment", "size", "color"]).to_string(index=False))

hist_tot = grid[(grid.ym >= pd.Period("2021-01", "M")) & (grid.ym <= TEST_END)].groupby("ym").units_sold.sum()
fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(hist_tot.index.to_timestamp(), hist_tot.values, "k-o", ms=3, label="Thực tế")
ax.plot([FORECAST_MONTH.to_timestamp()], [fcst[col].sum()], "o", color="C3", ms=8, label=f"Dự báo {FORECAST_MONTH}")
ax.set(title=f"Tổng units_sold: thực tế 2021–2022 và dự báo {FORECAST_MONTH}", ylabel="đơn vị")
ax.legend()
save(fig, f"forecast_{FORECAST_MONTH}".replace("-", "_"))
