# Giữ lệnh chạy cũ của dự án, mã chính nằm trong bt3_eda.py.
from pathlib import Path
import runpy

if __name__ == "__main__":
    runpy.run_path(str(Path(__file__).with_name("bt3_eda.py")), run_name="__main__")
