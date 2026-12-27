#!/usr/bin/env python3
"""读取 data/ 中的态矢与 MPS 实验结果，输出矢量 PDF 和 PNG 预览至 figs/。"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.plotting import plot_all_figures


if __name__ == "__main__":
    plot_all_figures()
