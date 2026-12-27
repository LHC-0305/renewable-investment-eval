"""便捷启动入口：python run_app.py（等价于在项目根目录执行 streamlit run app.py）。"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def main() -> int:
    """Invoke `streamlit run app.py` in the current interpreter environment."""
    app_path = Path(__file__).resolve().parent / "app.py"
    return subprocess.call([sys.executable, "-m", "streamlit", "run", str(app_path), *sys.argv[1:]])


if __name__ == "__main__":
    raise SystemExit(main())
