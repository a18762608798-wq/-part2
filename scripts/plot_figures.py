#!/usr/bin/env python3
"""论文插图生成入口：读取 data/exp_unified_results.json 并输出矢量 PDF/PNG 到 figs/。"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.plotting import plot_all_figures


if __name__ == "__main__":
    plot_all_figures()
