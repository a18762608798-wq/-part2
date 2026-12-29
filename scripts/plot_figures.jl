#!/usr/bin/env julia
"""批量重绘论文全部 5 张矢量图（PDF 与 PNG 输出至 figs/ 目录）。

推荐使用系统级预编译绘图镜像运行（冷启动 ~2 秒）：
    julia-img plot scripts/plot_figures.jl
"""

include(joinpath(@__DIR__, "..", "src", "Plotting.jl"))
using .Plotting

t0 = time()
plot_all_figures()
println("All 5 figures rendered in ", round(time() - t0; digits = 2), "s")
