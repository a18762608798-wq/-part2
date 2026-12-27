# Pauli 算符的对易分组与联合测量

量子计算课程论文项目（作者：韩懿杰）：围绕 Pauli 基二元编码、逐比特对易（QWC）与全局对易（GC）联合测量、零额外门开销的跨组数据复用（Shot Reuse），在 10 比特两类哈密顿量上完成数值验证，并分析两种方案在不同权重分布与物理平台下的优势边界。

## 目录结构

```text
.
├── Project.toml                # Julia 项目环境（通过 CondaPkg 统一管理 Python 环境）
├── Manifest.toml               # Julia 依赖锁文件
├── CondaPkg.toml               # 项目独立 Python 依赖清单（含 qiskit、qiskit-aer、qmeas 等）
├── src/                        # 可复用的核心实验与绘图模块
│   ├── models.py               # 10 比特砖墙纠缠初态与两类测试哈密顿量构造
│   ├── experiment.py           # QWC / GC 分组压缩、等预算采样与跨组复用实验内核
│   ├── shadow.py               # 无矩阵流式 Classical Shadow（随机 Pauli/Haar）与去随机化模块
│   └── plotting.py             # 论文正文与补充材料矢量图的 matplotlib 绘图实现
├── scripts/                    # 命令行入口脚本（薄包装，自动相对项目根定位路径）
│   ├── run_unified_exp.py      # 运行 QWC / GC 实验，产出 data/exp_unified_results.json
│   ├── run_shadow_exp.py       # 运行 Classical Shadow 与去随机化实验，产出 data/exp_shadow_results.json
│   ├── plot_figures.py         # 读取实验数据，输出矢量 PDF 与 PNG 预览至 figs/
│   └── build_paper.sh          # XeLaTeX + BibTeX 编译 main.tex 与 supplementary.tex
├── data/                       # 数值实验产出数据（可由脚本再生）
│   ├── exp_unified_results.json
│   └── exp_shadow_results.json
├── figs/                       # 论文插图 canonical 目录（正文 3 组矢量 PDF + PNG 预览）
│   ├── fig1_brickwall_circuit.{pdf,png}
│   ├── fig2_highweight_comparison.{pdf,png}
│   └── fig3_local_comparison.{pdf,png}
├── assets/fonts/               # 项目内置中文字体（Noto Serif CJK SC 与 SIL OFL LICENSE）
│   └── noto-serif-cjk/
└── docs/                       # 理论稿与 LaTeX 论文工程
    ├── 理论稿.md                # 与论文正文同步维护的 Markdown 稿件
    └── paper/
        ├── main.tex            # Communications Physics 中文审稿版式主文件（引用 ../../figs/）
        ├── supplementary.tex   # Communications Physics 中文补充材料（Classical Shadow 对照）
        ├── references.bib      # naturemag BibTeX 文献库
        ├── main.pdf            # 编译产出的正文 PDF
        ├── supplementary.pdf   # 编译产出的补充材料 PDF
        └── build/              # XeLaTeX / BibTeX 编译中间产物
```

## 环境搭建与复现

本项目遵循 Julia `Project.toml` + `CondaPkg.toml` 统一环境规范，不依赖外部 `.venv` 或系统 `pip`：

0. **初始化项目独立环境**（在项目根目录执行，自动在 `.CondaPkg/` 内构建隔离 Python 环境）：
   ```bash
   julia --project=. --startup-file=no -e 'using Pkg; Pkg.instantiate(); using CondaPkg; CondaPkg.resolve()'
   ```
   此后使用项目自带解释器 `.CondaPkg/.pixi/envs/default/bin/python` 运行全部脚本（若在无本地 `qmeas` 路径的其他机器复现，可将 `CondaPkg.toml` 中 `qmeas` 的 `version` 改为 `@ git+https://github.com/a18762608798-wq/qmeas.git`）。

1. **运行 10 比特数值实验**（总预算 $2\times 10^5$ shots，$T=200$ 轮）：
   ```bash
   .CondaPkg/.pixi/envs/default/bin/python scripts/run_unified_exp.py
   .CondaPkg/.pixi/envs/default/bin/python scripts/run_shadow_exp.py
   ```
   输出分别写入 `data/exp_unified_results.json` 与 `data/exp_shadow_results.json`。

2. **重绘论文插图**：
   ```bash
   .CondaPkg/.pixi/envs/default/bin/python scripts/plot_figures.py
   ```
   输出至 `figs/fig{1,2,3}_*.{pdf,png}`。

3. **编译论文 PDF**（依赖 `latexmk`、`xelatex`、`bibtex` 与项目内置 `assets/fonts/noto-serif-cjk/` 字体）：
   ```bash
   bash scripts/build_paper.sh
   ```
   按 *Communications Physics* 中文审稿版式输出至 `docs/paper/main.pdf` 与 `docs/paper/supplementary.pdf`（中间文件隔离在 `docs/paper/build/`）。
