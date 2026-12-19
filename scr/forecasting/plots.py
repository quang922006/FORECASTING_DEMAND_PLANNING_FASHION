"""Vẽ ảnh kết quả cho một mô hình, lưu vào figures/<tên mô hình>/.

Chạy: python scr/forecasting/plots.py ridge   (sau models_prediction.py; không ghi tên thì vẽ ridge)
Đọc:  processed_data/model_predictions.csv, raw_data/Data/products.csv
Ghi:  figures/<tên mô hình>/monthly_total.png, actual_vs_forecast.png, top_forecast.png
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")   # vẽ thẳng ra file, không mở cửa sổ
import matplotlib.pyplot as plt
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG = yaml.safe_load((ROOT / "config" / "config.yaml").read_text(encoding="utf-8"))
PREDICTIONS = ROOT / "processed_data" / "model_predictions.csv"
PRODUCTS = ROOT / "raw_data" / "Data" / "products.csv"
TEST_YEAR = str(CONFIG["split"]["test_year"])
TOP = 15   # số sản phẩm trong biểu đồ top_forecast

# Màu: xanh = dự báo, gần đen = số thật, xám = chữ phụ và lưới
BLUE, INK, GRAY, GRID = "#257de0", "#191919", "#666666", "#e7e7e7"
plt.rcParams.update({
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c2c2c2", "axes.axisbelow": True,
    "axes.labelcolor": GRAY, "xtick.color": GRAY, "ytick.color": GRAY, "grid.color": GRID, "grid.linewidth": .8,
    "axes.titlelocation": "left", "axes.titleweight": "bold", "axes.titlesize": 12, "axes.titlepad": 12,
})


def plot_monthly_total(df, model):
    """Tổng bán thật và dự báo theo tháng. Tháng cuối chỉ có dự báo."""
    # min_count=1: tháng chưa có số thật để trống thay vì ra 0
    total = df.groupby("ym")[["units_sold", model]].sum(min_count=1)
    total.index = pd.PeriodIndex(total.index, freq="M").to_timestamp()
    last_month, last_value = total.index[-1], total[model].iloc[-1]

    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(total.units_sold, color=INK, lw=2, label="Bán thật")
    ax.plot(total[model], color=BLUE, lw=2, label=f"Dự báo ({model})")

    # Chấm tròn và nhãn số cho tháng cần dự báo
    ax.plot(total.index[-1:], total[model].iloc[-1:], "o", color=BLUE, ms=8)
    ax.annotate(f"{last_month:%m/%Y}: {last_value:,.0f}", (last_month, last_value),
                xytext=(0, -18), textcoords="offset points", ha="center", color=INK)

    # Vạch dọc đánh dấu đầu năm test
    ax.axvline(pd.Timestamp(f"{TEST_YEAR}-01-01"), color="#c2c2c2", lw=1)
    ax.text(pd.Timestamp(f"{TEST_YEAR}-01-08"), .97, f"Test {TEST_YEAR}", transform=ax.get_xaxis_transform(),
            va="top", color=GRAY)

    ax.set(title="Tổng lượng bán theo tháng: thật và dự báo", ylabel="Số sản phẩm", ylim=(0, None))
    ax.yaxis.set_major_formatter("{x:,.0f}")
    ax.grid(axis="y")
    ax.legend(frameon=False, loc="lower left", ncols=2, labelcolor=INK)
    return fig


def plot_actual_vs_forecast(df, model):
    """Mỗi chấm là một sản phẩm trong một tháng của năm test. Càng gần đường chéo càng đúng."""
    test = df[df.ym.str.startswith(TEST_YEAR)]
    top = test[["units_sold", model]].max().max() * 1.2   # giới hạn trục: số lớn nhất + 20%
    ticks = [t for t in [0, 1, 3, 10, 30, 100, 300, 1000] if t <= top]

    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    ax.plot([0, top], [0, top], color=INK, lw=1)   # đường chéo: dự báo = thật
    ax.scatter(test.units_sold, test[model], s=14, color=BLUE, alpha=.25, linewidths=0)

    # symlog: thang log nhưng vẫn hiện được số 0 (phần lớn SKU bán ít, vài SKU bán hàng trăm)
    ax.set_xscale("symlog")
    ax.set_yscale("symlog")
    ax.set_xticks(ticks, labels=ticks)
    ax.set_yticks(ticks, labels=ticks)
    ax.set_xticks([], minor=True)
    ax.set_yticks([], minor=True)

    ax.set(title=f"Bán thật và dự báo của từng sản phẩm, {TEST_YEAR} ({model})", xlim=(-.2, top), ylim=(-.2, top),
           xlabel="Bán thật trong tháng (thang log)", ylabel="Dự báo trong tháng (thang log)", aspect="equal")
    ax.grid()
    ax.text(.04, .96, "Trên đường chéo: dự báo thừa", transform=ax.transAxes, va="top", color=GRAY)
    ax.text(.96, .1, "Dưới đường chéo: dự báo thiếu", transform=ax.transAxes, ha="right", color=GRAY)
    return fig


def plot_top_forecast(df, model):
    """Các sản phẩm được dự báo bán nhiều nhất trong tháng tới."""
    month = df.ym.max()
    top = df[df.ym == month].nlargest(TOP, model)
    top = top.merge(pd.read_csv(PRODUCTS), on="product_id", validate="one_to_one")
    labels = top.product_id.astype(str) + " · " + top.product_name + " · " + top["size"] + " · " + top.color

    fig, ax = plt.subplots(figsize=(9, 5.5))
    bars = ax.barh(labels, top[model], color=BLUE, height=.65)
    ax.bar_label(bars, fmt="{:,.0f}", padding=4, color=INK)
    ax.invert_yaxis()   # SKU lớn nhất lên trên cùng
    ax.set(title=f"{TOP} sản phẩm dự báo bán nhiều nhất, {month} ({model})", xlabel="Số sản phẩm dự báo bán")
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    ax.spines["left"].set_visible(False)
    return fig


PLOTS = {"monthly_total": plot_monthly_total, "actual_vs_forecast": plot_actual_vs_forecast,
         "top_forecast": plot_top_forecast}


def main():
    df = pd.read_csv(PREDICTIONS)
    models = list(df.columns.drop(["product_id", "ym", "units_sold"]))
    parser = argparse.ArgumentParser()
    parser.add_argument("model", nargs="?", default="ridge", choices=models)   # không ghi tên thì vẽ ridge
    model = parser.parse_args().model

    out = ROOT / "figures" / model
    out.mkdir(parents=True, exist_ok=True)
    for name, plot in PLOTS.items():
        fig = plot(df, model)
        fig.savefig(out / f"{name}.png", dpi=130, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved {(out / name).relative_to(ROOT)}.png")


if __name__ == "__main__":
    main()
