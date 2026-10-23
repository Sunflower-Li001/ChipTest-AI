"""兼容首次深链接：进入统一导航，不绕过制造数据任务选择。"""
from pathlib import Path
import runpy

runpy.run_path(str(Path(__file__).resolve().parents[1] / "learn_app.py"), run_name="__main__")
