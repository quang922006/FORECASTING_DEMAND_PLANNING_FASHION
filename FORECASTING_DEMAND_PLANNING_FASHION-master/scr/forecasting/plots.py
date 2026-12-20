"""BƯỚC 6: Vẽ 3 hình kết quả cho một mô hình, lưu vào figures/<tên mô hình>/.

Chạy: python scr/forecasting/plots.py xgboost   (sau models_prediction.py; không ghi tên thì vẽ xgboost, mô hình tốt nhất)
      python scr/forecasting/plots.py ridge     (vẽ cho ridge)
Đọc:  processed_data/model_predictions.csv, raw_data/Data/products.csv

3 HÌNH
    monthly_total.png      : tổng bán thật và dự báo theo tháng → mô hình có bắt được mùa vụ không?
    actual_vs_forecast.png : từng SKU-tháng của năm test → dự báo thừa hay thiếu, ở mức bán nào?
    top_forecast.png       : 15 SKU dự báo bán nhiều nhất tháng tới → cần chuẩn bị hàng cho SKU nào?
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")              # vẽ ra file, không mở cửa sổ (chạy được cả khi không có màn hình)
import matplotlib.pyplot as plt
import pandas as pd
import yaml

# ── Đường dẫn và cấu hình ─────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parents[2]
CONFIG = yaml.safe_load((ROOT / "config" / "config.yaml").read_text(encoding="utf-8"))
PREDICTIONS = ROOT / "processed_data" / "model_predictions.csv"
PRODUCTS = ROOT / "raw_data" / "Data" / "products.csv"
TEST_YEAR = str(CONFIG["split"]["test_year"])   # "2022"
TOP = 15                                        # số SKU trong hình top_forecast

# ── Kiểu dáng chung cho mọi hình ─────────────────────────────────────────────────────
BLUE, INK, GRAY, GRID = "#257de0", "#191919", "#666666", "#e7e7e7"   # dự báo, chữ chính, chữ phụ, lưới
plt.rcParams.update({
    "axes.spines.top": False, "axes.spines.right": False,          # bỏ viền trên và phải
    "axes.edgecolor": "#c2c2c2", "axes.axisbelow": True,           # lưới nằm dưới dữ liệu
    "axes.labelcolor": GRAY, "xtick.color": GRAY, "ytick.color": GRAY,
    "grid.color": GRID, "grid.linewidth": .8,
    "axes.titlelocation": "left", "axes.titleweight": "bold", "axes.titlesize": 12, "axes.titlepad": 12,
})


def plot_monthly_total(df, model):
    """Hình 1: tổng bán thật và dự báo theo tháng. Tháng cuối chỉ có dự báo (chấm tròn)."""
    # Cộng mọi SKU theo tháng. min_count=1: tháng tương lai không có số bán thật thì để trống, không ghi 0.
    total = df.groupby("ym")[["units_sold", model]].sum(min_count=1)
    total.index = pd.PeriodIndex(total.index, freq="M").to_timestamp()   # "2022-01" → ngày, để trục x hiểu là thời gian

    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(total.units_sold, color=INK, lw=2, label="Bán thật")
    ax.plot(total[model], color=BLUE, lw=2, label=f"Dự báo ({model})")

    # Đánh dấu và ghi số cho tháng tương lai (điểm cuối)
    last_month, last_value = total.index[-1], total[model].iloc[-1]
    ax.plot(total.index[-1:], total[model].iloc[-1:], "o", color=BLUE, ms=8)
    ax.annotate(f"{last_month:%m/%Y}: {last_value:,.0f}", (last_month, last_value),
                xytext=(0, -18), textcoords="offset points", ha="center", color=INK)

    # Vạch dọc ngăn cách năm validation và năm test
    ax.axvline(pd.Timestamp(f"{TEST_YEAR}-01-01"), color="#c2c2c2", lw=1)
    ax.text(pd.Timestamp(f"{TEST_YEAR}-01-08"), .97, f"Test {TEST_YEAR}", transform=ax.get_xaxis_transform(),
            va="top", color=GRAY)

    ax.set(title="Tổng lượng bán theo tháng: thật và dự báo", ylabel="Số sản phẩm", ylim=(0, None))
    ax.yaxis.set_major_formatter("{x:,.0f}")       # 5000 → 5,000
    ax.grid(axis="y")
    ax.legend(frameon=False, loc="lower left", ncols=2, labelcolor=INK)
    return fig


def plot_actual_vs_forecast(df, model):
    """Hình 2: mỗi chấm là một SKU trong một tháng của năm test. Càng gần đường chéo càng đúng."""
    test = df[df.ym.str.startswith(TEST_YEAR)]
    top = test[["units_sold", model]].max().max() * 1.2        # giới hạn trục: số lớn nhất + 20%

    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    ax.plot([0, top], [0, top], color=INK, lw=1)               # đường chéo: dự báo = thật
    ax.scatter(test.units_sold, test[model], s=14, color=BLUE, alpha=.25, linewidths=0)

    # Thang symlog: giống thang log (dãn vùng số nhỏ, nén vùng số lớn) nhưng vẫn hiện được số 0.
    # Cần vì đa số SKU bán 0–10 cái, chỉ vài SKU bán hàng trăm.
    ticks = [t for t in [0, 1, 3, 10, 30, 100, 300, 1000] if t <= top]
    for axis in (ax.xaxis, ax.yaxis):
        axis.axes.set(**{f"{axis.axis_name}scale": "symlog"})
        axis.set_ticks(ticks, labels=ticks)
        axis.set_ticks([], minor=True)

    ax.set(title=f"Bán thật và dự báo của từng sản phẩm, {TEST_YEAR} ({model})", xlim=(-.2, top), ylim=(-.2, top),
           xlabel="Bán thật trong tháng (thang log)", ylabel="Dự báo trong tháng (thang log)", aspect="equal")
    ax.grid()
    ax.text(.04, .96, "Trên đường chéo: dự báo thừa", transform=ax.transAxes, va="top", color=GRAY)
    ax.text(.96, .1, "Dưới đường chéo: dự báo thiếu", transform=ax.transAxes, ha="right", color=GRAY)
    return fig


def plot_top_forecast(df, model):
    """Hình 3: các SKU được dự báo bán nhiều nhất trong tháng tới."""
    month = df.ym.max()                                         # tháng tương lai
    top = df[df.ym == month].nlargest(TOP, model)               # 15 SKU có dự báo cao nhất
    top = top.merge(pd.read_csv(PRODUCTS), on="product_id", validate="one_to_one")   # thêm tên, size, màu

    # Nhãn mỗi thanh, ví dụ: "449 · SaigonFlex UM-54 · M · yellow"
    labels = top.product_id.astype(str) + " · " + top.product_name + " · " + top["size"] + " · " + top.color

    fig, ax = plt.subplots(figsize=(9, 5.5))
    bars = ax.barh(labels, top[model], color=BLUE, height=.65)
    ax.bar_label(bars, fmt="{:,.0f}", padding=4, color=INK)    # ghi số ở cuối mỗi thanh
    ax.invert_yaxis()                                           # SKU bán nhiều nhất nằm trên cùng
    ax.set(title=f"{TOP} sản phẩm dự báo bán nhiều nhất, {month} ({model})", xlabel="Số sản phẩm dự báo bán")
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    ax.spines["left"].set_visible(False)
    return fig


def main():
    df = pd.read_csv(PREDICTIONS)

    # Đọc tên mô hình từ dòng lệnh. Chỉ chấp nhận tên có cột trong model_predictions.csv.
    models = list(df.columns.drop(["product_id", "ym", "units_sold"]))   # ["ridge", "xgboost"]
    parser = argparse.ArgumentParser()
    parser.add_argument("model", nargs="?", default="xgboost", choices=models)
    model = parser.parse_args().model

    out = ROOT / "figures" / model
    out.mkdir(parents=True, exist_ok=True)

    plots = {"monthly_total": plot_monthly_total,
             "actual_vs_forecast": plot_actual_vs_forecast,
             "top_forecast": plot_top_forecast}
    for name, plot in plots.items():
        fig = plot(df, model)
        fig.savefig(out / f"{name}.png", dpi=130, bbox_inches="tight")
        plt.close(fig)                                          # giải phóng bộ nhớ
        print(f"Saved {(out / name).relative_to(ROOT)}.png")


if __name__ == "__main__":
    main()
