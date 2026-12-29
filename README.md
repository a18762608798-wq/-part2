# Pauli 算符的对易分组与联合测量

韩懿杰的量子计算课程论文。所有正文实验共用两轮非均匀 Ising 演化与局域旋转制备的极化纠缠态，全部计算基于原生 Julia 量子计算套件 `QuKit.jl`（`QuKitCore`、`QuKitAer`、`QuKitAddons` + `CUDA.jl`）。10 比特态矢实验比较 QWC 和 GC 等方案；10 至 50 比特 GPU-MPS 实验分别比较少分组 QWC 与固定互异基数的联合 QWC。GC 仅参与态矢对照。

## 目录结构

```text
.
├── Project.toml                # Julia 项目环境（QuKitCore/Aer/Addons + CUDA + JSON3 + CondaPkg）
├── Manifest.toml               # Julia 依赖锁文件
├── CondaPkg.toml               # 仅保留 matplotlib/numpy 用于论文出图
├── src/                        # 核心实验模块（Julia）与论文绘图模块（Python）
│   ├── Part2.jl                # 主模块入口
│   ├── Models.jl               # 极化纠缠初态与两类测试哈密顿量构造
│   ├── UnifiedExp.jl           # 10 比特 QWC / GC 分组压缩、等预算采样与跨组复用
│   ├── ShadowExp.jl            # 无矩阵流式 Classical Shadow（随机 Pauli/Haar）与去随机化
│   ├── MPSScalingExp.jl        # 10 至 50 比特 GPU-MPS 批量采样、4-body 交叉二阶矩与联合 QWC 理论
│   └── plotting.py             # 论文正文与补充材料矢量图的 matplotlib 绘图实现
├── scripts/                    # 命令行入口脚本
│   ├── run_unified_exp.jl      # 运行 10 比特 QWC / GC 实验，产出 data/exp_unified_results.json
│   ├── run_shadow_exp.jl       # 运行 10 比特 Classical Shadow 与去随机化实验，产出 data/exp_shadow_results.json
│   ├── run_qwc_mps_scaling.jl  # 运行 10 至 50 比特 GPU-MPS 扩展实验，产出 data/exp_qwc_mps_scaling.json
│   ├── run_joint_qwc_exp.jl    # 运行表 4 联合 QWC、去随机化对照与 4-body 理论协方差，产出 data/exp_joint_qwc.json
│   ├── check_polarized_state.jl # 初态 MPS 精度与局域连通关联校验
│   ├── check_joint_qwc.jl      # 优化约束、Jackknife 统计与 10 比特全枚举方差校验
│   ├── bench_gpu_precision.jl  # GPU FP32 vs FP64 精度与耗时基准，产出 data/bench_gpu_precision.json
│   ├── plot_figures.py         # 读取 data/*.json 并批量重绘论文全部矢量图至 figs/
│   └── build_paper.sh          # 调用 latexmk + xelatex 编译正文与补充材料 PDF
├── data/                       # 结构化实验原始数据（JSON，供绘图与表格复现）
│   ├── exp_unified_results.json
│   ├── exp_shadow_results.json
│   ├── exp_qwc_mps_scaling.json
│   ├── exp_joint_qwc.json
│   └── bench_gpu_precision.json
├── figs/                       # 论文矢量图（PDF）与预览图（PNG）
│   ├── fig1_brickwall_circuit.{pdf,png}
│   ├── fig2_highweight_comparison.{pdf,png}
│   ├── fig3_local_comparison.{pdf,png}
│   ├── fig4_mps_scaling.{pdf,png}
│   └── fig5_joint_qwc.{pdf,png}
├── assets/fonts/               # 项目内置中文字体（Noto Serif CJK SC 与 SIL OFL LICENSE）
│   └── noto-serif-cjk/
└── docs/                       # 理论稿与 LaTeX 论文工程
    ├── 理论稿.md                # 论文正文的 Markdown 编辑稿
    └── paper/
        ├── main.tex            # Communications Physics 中文审稿版式主文件
        ├── supplementary.tex   # Communications Physics 中文补充材料
        ├── references.bib      # naturemag BibTeX 文献库
        ├── main.pdf            # 编译产出的正文 PDF
        ├── supplementary.pdf   # 编译产出的补充材料 PDF
        └── build/              # XeLaTeX / BibTeX 编译中间产物
```

## 环境搭建与复现

本项目全部数值实验由纯 Julia 驱动，Python 仅通过 `CondaPkg` 保留 `matplotlib` / `numpy` 负责论文出图：

0. **初始化项目环境**（在项目根目录执行）：
   ```bash
   julia --project=. --startup-file=no -e 'using Pkg; Pkg.instantiate(); using CondaPkg; CondaPkg.resolve()'
   ```

1. **运行 10 比特数值实验**（总预算 $2\times 10^5$ shots，$T=200$ 轮）：
   ```bash
   export OPENBLAS_NUM_THREADS=1 JULIA_EXCLUSIVE=1
   julia --threads=24 --project=. scripts/run_unified_exp.jl
   julia --threads=24 --project=. scripts/run_shadow_exp.jl
   julia --threads=24 --project=. scripts/bench_gpu_precision.jl
   ```
   输出分别写入 `data/exp_unified_results.json`、`data/exp_shadow_results.json` 与 `data/bench_gpu_precision.json`。

2. **运行 10 至 50 比特 GPU-MPS 扩展与联合 QWC 实验**：
   ```bash
   export OPENBLAS_NUM_THREADS=1 JULIA_EXCLUSIVE=1
   julia --threads=24 --project=. scripts/check_polarized_state.jl
   julia --threads=24 --project=. scripts/run_qwc_mps_scaling.jl
   julia --threads=24 --project=. scripts/run_joint_qwc_exp.jl
   julia --threads=24 --project=. scripts/check_joint_qwc.jl
   ```
   每个规模按一体与二体算符池的 $100/435$ 抽取固定实例，每种方案各重复 2,000 轮，每轮严格测量 20,000 次。条件采样采用 FP32，参考期望与 4-body 交叉二阶矩通过 FP64 MPS 收缩计算。表 3 和图 4 取自 `data/exp_qwc_mps_scaling.json`，表 4 和图 5 取自 `data/exp_joint_qwc.json`（联合 QWC 与表 3 去随机化匹配互异基数 97、100、100、100、100）。`check_joint_qwc.jl` 在 10 比特下逐基枚举全部 1,024 种读出核验理论总误差。

3. **重绘论文插图**：
   ```bash
   .CondaPkg/.pixi/envs/default/bin/python scripts/plot_figures.py
   ```
   输出至 `figs/fig{1,2,3,4,5}_*.{pdf,png}`。

4. **编译论文 PDF**（依赖 `latexmk`、`xelatex`、`bibtex` 与项目内置 `assets/fonts/noto-serif-cjk/` 字体）：
   ```bash
   bash scripts/build_paper.sh
   ```
   按 *Communications Physics* 中文审稿版式输出至 `docs/paper/main.pdf` 与 `docs/paper/supplementary.pdf`（中间文件隔离在 `docs/paper/build/`）。
