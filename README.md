# Pauli 算符的对易分组与联合测量

量子计算课程论文项目（作者：韩懿杰）：围绕 Pauli 基二元编码、逐比特对易（QWC）与全局对易（GC）联合测量、零额外门开销的跨组数据复用（Shot Reuse），在 10 比特两类哈密顿量上完成数值验证，并分析两种方案在不同权重分布与物理平台下的优势边界。

## 目录结构

```text
.
├── src/                        # 可复用的核心实验与绘图模块
│   ├── models.py               # 10 比特砖墙纠缠初态与两类测试哈密顿量构造
│   ├── experiment.py           # QWC / GC 分组压缩、等预算采样与跨组复用实验内核
│   └── plotting.py             # 论文 3 张矢量图的 matplotlib 绘图实现
├── scripts/                    # 命令行入口脚本（薄包装，自动相对项目根定位路径）
│   ├── run_unified_exp.py      # 运行 10 比特统一口径实验，产出 data/exp_unified_results.json
│   ├── plot_figures.py         # 读取实验数据，输出矢量 PDF 与 PNG 预览至 figs/
│   └── build_paper.sh          # XeLaTeX 两遍编译 docs/paper/main.tex -> docs/paper/main.pdf
├── data/                       # 数值实验产出数据（可由 scripts/run_unified_exp.py 再生）
│   └── exp_unified_results.json
├── figs/                       # 论文插图 canonical 目录（3 组矢量 PDF + PNG 预览）
│   ├── fig1_brickwall_circuit.{pdf,png}
│   ├── fig2_qwc_vs_gc.{pdf,png}
│   └── fig3_shot_reuse.{pdf,png}
├── assets/fonts/               # 项目内置中文字体（Noto Serif CJK SC 与 SIL OFL LICENSE）
│   └── noto-serif-cjk/
└── docs/                       # 理论稿与 LaTeX 论文工程
    ├── 理论稿.md                # 与论文正文同步维护的 Markdown 稿件
    └── paper/
        ├── main.tex            # Communications Physics 中文审稿版式主文件（引用 ../../figs/）
        ├── references.bib      # naturemag BibTeX 文献库
        ├── main.pdf            # 编译产出的最终 PDF
        └── build/              # XeLaTeX / BibTeX 编译中间产物
```

## 复现与编译

1. **运行 10 比特数值实验**（依赖包含 `qiskit`、`qiskit-aer`、`qmeas` 的 Python 环境）：
   ```bash
   python3 scripts/run_unified_exp.py
   ```
   输出写入 `data/exp_unified_results.json`。

2. **重绘论文插图**（仅依赖 `matplotlib`、`numpy`）：
   ```bash
   python3 scripts/plot_figures.py
   ```
   输出至 `figs/fig{1,2,3}_*.{pdf,png}`。

3. **编译论文 PDF**（依赖 `latexmk`、`xelatex`、`bibtex` 与项目内置 `assets/fonts/noto-serif-cjk/` 字体）：
   ```bash
   bash scripts/build_paper.sh
   ```
   按 *Communications Physics* 中文审稿版式输出至 `docs/paper/main.pdf`（中间文件隔离在 `docs/paper/build/`）。
