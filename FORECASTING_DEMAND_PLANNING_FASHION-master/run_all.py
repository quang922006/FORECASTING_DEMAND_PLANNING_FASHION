"""Chạy toàn bộ pipeline dự báo và tồn kho theo đúng thứ tự, bằng một lệnh.

Chạy:
    python run_all.py              chạy tất cả các bước
    python run_all.py --list       xem danh sách các bước và số thứ tự
    python run_all.py --from 5     chạy từ bước 5 đến hết (bỏ qua bước 4 huấn luyện mô hình, khoảng 3 phút)
    python run_all.py --to 3       chạy từ đầu đến hết bước 3
    python run_all.py --from 7 --to 8   chỉ chạy lại phần tồn kho

THỨ TỰ CÁC BƯỚC (bước sau đọc file do bước trước ghi ra)
    1. build_panel        raw_data/Data            → processed_data/panel.csv
    2. build_features     panel.csv                → features.csv
    3. baseline           features.csv             → baseline_predictions.csv
    4. models_prediction  features.csv             → model_predictions.csv
    5. evaluation         2 file dự báo            → evaluated_validation.csv, evaluated_test.csv
    6. plots              model_predictions.csv    → figures/xgboost/, figures/ridge/
    7. optimization       dự báo + panel           → inventory_plan.csv
    8. stock_health       dự báo + panel           → stock_health.csv

Sửa config/config.yaml xong thì chạy lại từ bước bị ảnh hưởng trở đi:
    mục data → từ bước 1     mục split → từ bước 2     mục models → từ bước 4     mục inventory → từ bước 7

EDA (scr/eda/EDA.py) không nằm trong pipeline: đó là phân tích một lần để đọc, không tạo file cho bước nào dùng.
"""
import argparse
import importlib.util
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# (số thứ tự, tên bước, file script, tham số thêm)
STEPS = [
    (1, "Dựng panel SKU × tháng", "scr/data/build_panel.py", []),
    (2, "Tạo 28 đặc trưng", "scr/features/build_features.py", []),
    (3, "Dự báo baseline (MA3, seasonal naive)", "scr/forecasting/baseline.py", []),
    (4, "Huấn luyện Ridge và XGBoost (chậm nhất)", "scr/forecasting/models_prediction.py", []),
    (5, "Chấm điểm các mô hình", "scr/forecasting/evaluation.py", []),
    (6, "Vẽ biểu đồ", "scr/forecasting/plots.py", [["xgboost"], ["ridge"]]),   # chạy 2 lần, mỗi mô hình 1 lần
    (7, "Kế hoạch đặt hàng (SS, ROP, EOQ)", "scr/inventory/optimization.py", []),
    (8, "Sức khỏe tồn kho", "scr/inventory/stock_health.py", []),
]

# Thư viện cần có. Tên dùng khi import → tên dùng khi cài bằng pip
REQUIRED = {"numpy": "numpy", "pandas": "pandas", "yaml": "PyYAML", "matplotlib": "matplotlib",
            "sklearn": "scikit-learn", "xgboost": "xgboost"}


def check_environment():
    """Dừng sớm, báo rõ ràng nếu Python đang dùng thiếu thư viện.

    Hay gặp khi máy có nhiều bản Python: cài thư viện vào bản này nhưng lại chạy bằng bản kia.
    """
    print(f"Python: {sys.version.split()[0]}  ({sys.executable})")
    missing = [pip_name for module, pip_name in REQUIRED.items() if importlib.util.find_spec(module) is None]
    if missing:
        print(f"\nThiếu thư viện trong bản Python này: {', '.join(missing)}")
        print(f'Cài bằng lệnh:  "{sys.executable}" -m pip install -r requirements.txt')
        sys.exit(1)


def run_step(number, name, script, arg_sets):
    """Chạy 1 bước bằng chính bản Python đang chạy run_all.py. Trả về True nếu thành công."""
    print(f"\n{'=' * 80}\nBƯỚC {number}. {name}   ({script})\n{'=' * 80}", flush=True)

    # PYTHONUTF8=1: in được tiếng Việt trên Windows (không có thì có thể lỗi UnicodeEncodeError)
    env = {**os.environ, "PYTHONUTF8": "1"}
    start = time.time()
    for args in arg_sets or [[]]:          # không có tham số thì chạy đúng 1 lần
        result = subprocess.run([sys.executable, str(ROOT / script), *args], cwd=ROOT, env=env)
        if result.returncode != 0:
            print(f"\n✗ Bước {number} lỗi (mã lỗi {result.returncode}). Dừng lại; các bước sau chưa chạy.")
            print(f"  Sửa lỗi xong, chạy tiếp từ bước này:  python run_all.py --from {number}")
            return False
    print(f"✓ Bước {number} xong sau {time.time() - start:.0f} giây", flush=True)
    return True


def main():
    # In tiếng Việt an toàn cho chính file này
    sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Chạy pipeline dự báo và tồn kho.")
    parser.add_argument("--from", dest="first", type=int, default=1, help="bắt đầu từ bước số mấy (mặc định 1)")
    parser.add_argument("--to", dest="last", type=int, default=len(STEPS), help="dừng sau bước số mấy (mặc định bước cuối)")
    parser.add_argument("--list", action="store_true", help="chỉ in danh sách các bước rồi thoát")
    args = parser.parse_args()

    if args.list:
        for number, name, script, _ in STEPS:
            print(f"{number}. {name:<42} {script}")
        return

    if not 1 <= args.first <= args.last <= len(STEPS):
        parser.error(f"cần 1 ≤ --from ≤ --to ≤ {len(STEPS)}")

    check_environment()
    start = time.time()
    for number, name, script, arg_sets in STEPS:
        if args.first <= number <= args.last:
            if not run_step(number, name, script, arg_sets):
                sys.exit(1)
    print(f"\nHoàn tất bước {args.first} đến {args.last} sau {time.time() - start:.0f} giây.")


if __name__ == "__main__":
    main()
