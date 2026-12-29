"""使用 CairoMakie 绘制论文全部 5 张矢量图（输出 PDF 与 PNG 到 figs/ 目录）。
通过系统共享镜像 `julia-img plot scripts/plot_figures.jl` 运行，约 2 秒完成全套出图。"""
module Plotting

using CairoMakie
using GeometryBasics
using JSON3
using LaTeXStrings
using Printf
using Statistics

export plot_fig1_brickwall_circuit,
       plot_fig2_highweight_comparison,
       plot_fig3_local_comparison,
       plot_fig4_mps_scaling,
       plot_fig5_joint_qwc,
       plot_all_figures

const REPO_ROOT = abspath(joinpath(@__DIR__, ".."))
const DATA_DIR = joinpath(REPO_ROOT, "data")
const FIG_DIR = joinpath(REPO_ROOT, "figs")

# 统一配色方案
const C_QWC = "#2B5B84"     # 深海蓝：QWC（0 CNOT）
const C_GC = "#1B7F5C"      # 松石绿：GC
const C_DERAND = "#D97706"  # 琥珀橙：去随机化 Pauli（0 CNOT）
const C_PAULI = "#7C5295"   # 紫罗兰：随机正交 Pauli（0 CNOT）
const C_HAAR = "#C44E52"    # 砖红：随机单比特 Haar（0 CNOT）
const C_GRAY = "#666666"
const C_TEXT = "#1A1A1A"
const C_SPINE = "#333333"

function _resolve_cjk_fonts()
    sys_reg = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    sys_bold = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
    if isfile(sys_reg) && isfile(sys_bold)
        return (; regular = sys_reg, bold = sys_bold, italic = sys_reg, bold_italic = sys_bold)
    end
    loc_reg = joinpath(REPO_ROOT, "assets", "fonts", "noto-serif-cjk", "NotoSerifCJKsc-Regular.otf")
    loc_bold = joinpath(REPO_ROOT, "assets", "fonts", "noto-serif-cjk", "NotoSerifCJKsc-Bold.otf")
    if isfile(loc_reg) && isfile(loc_bold)
        return (; regular = loc_reg, bold = loc_bold, italic = loc_reg, bold_italic = loc_bold)
    end
    return (; regular = "DejaVu Sans", bold = "DejaVu Sans Bold")
end

function _paper_theme()
    fonts = _resolve_cjk_fonts()
    return Theme(
        fonts = fonts,
        fontsize = 11,
        textcolor = C_TEXT,
        Axis = (
            spinewidth = 0.9,
            leftspinecolor = C_SPINE,
            bottomspinecolor = C_SPINE,
            topspinevisible = false,
            rightspinevisible = false,
            xtickcolor = C_SPINE,
            ytickcolor = C_SPINE,
            xticklabelcolor = "#222222",
            yticklabelcolor = "#222222",
            xticklabelsize = 10,
            yticklabelsize = 10,
            xlabelsize = 11,
            ylabelsize = 11,
            titlesize = 12,
            titlefont = :bold,
            titlegap = 8,
            xgridvisible = false,
            ygridvisible = true,
            ygridstyle = :dash,
            ygridcolor = (:gray50, 0.28),
            xminorgridvisible = false,
            yminorgridvisible = false,
        ),
    )
end

function save_fig(fig::Figure, stem::AbstractString; fig_dir::AbstractString = FIG_DIR)
    mkpath(fig_dir)
    pdf_path = joinpath(fig_dir, "$(stem).pdf")
    png_path = joinpath(fig_dir, "$(stem).png")
    save(pdf_path, fig)
    save(png_path, fig; px_per_unit = 2.5)
    println("Saved: $(basename(pdf_path)) / $(basename(png_path))")
end

function _rounded_rect_pts(cx::Real, cy::Real, w::Real, h::Real, r::Real; n_arc::Int = 8)
    x0, x1 = cx - w / 2, cx + w / 2
    y0, y1 = cy - h / 2, cy + h / 2
    rr = min(r, w / 2, h / 2)
    pts = Point2f[]
    sizehint!(pts, 4 * n_arc)
    corners = (
        (x1 - rr, y0 + rr, -pi / 2, 0.0),
        (x1 - rr, y1 - rr, 0.0, pi / 2),
        (x0 + rr, y1 - rr, pi / 2, pi),
        (x0 + rr, y0 + rr, pi, 3pi / 2),
    )
    for (xc, yc, a0, a1) in corners
        for t in range(a0, a1; length = n_arc)
            push!(pts, Point2f(xc + rr * cos(t), yc + rr * sin(t)))
        end
    end
    return pts
end

function _get_nu_entry(entries, nu::Int)
    for e in entries
        Int(e["num_settings"]) == nu && return e
    end
    error("num_settings=$nu not found")
end

"""图 1：10 比特一维极化纠缠初态制备与测量换基线路示意图。"""
function plot_fig1_brickwall_circuit(; fig_dir::AbstractString = FIG_DIR)
    with_theme(_paper_theme()) do
        n_qubits = 10
        fig = Figure(size = (920, 410), figure_padding = (8, 12, 8, 10))
        ax = Axis(fig[1, 1])
        hidedecorations!(ax)
        hidespines!(ax)

        y_pos = [0.62 * (n_qubits - 1 - k) for k in 0:(n_qubits - 1)]
        x_start = 0.0
        x_basis, x_meas, x_end = 11.6, 12.95, 13.42

        # 比特连线与左端标签
        for k in 0:(n_qubits - 1)
            y = y_pos[k + 1]
            lines!(ax, [x_start, x_end], [y, y]; color = C_SPINE, linewidth = 1.05)
            text!(ax, x_start - 0.16, y; text = LaTeXString("q_{$k}\\;|0\\rangle"),
                  align = (:right, :center), fontsize = 10.5)
        end

        function draw_gate!(cx, cy, label; w = 0.96, h = 0.37, fc = "#EEF4FA", ec = C_QWC, fs = 9.0, r = 0.07)
            pts = _rounded_rect_pts(cx, cy, w, h, r)
            poly!(ax, pts; color = fc, strokecolor = ec, strokewidth = 1.05)
            if !isempty(label)
                text!(ax, cx, cy; text = label, align = (:center, :center), fontsize = fs, color = C_TEXT)
            end
        end

        for k in 0:(n_qubits - 1)
            y = y_pos[k + 1]
            draw_gate!(0.72, y, L"R_y(\pi/2)")
            for layer in (0, 1)
                start = 1.94 + 3.33 * layer
                if k < n_qubits - 1
                    draw_gate!(
                        start + 1.1 * (k % 2), y - 0.31,
                        LaTeXString("R_{zz}(\\gamma_{$k,$layer})");
                        h = 0.98, fc = "#EAF6F0", ec = C_GC, fs = 8.4,
                    )
                end
                draw_gate!(start + 2.2, y, LaTeXString("R_x(\\beta_{$k,$layer})"); fs = 8.8)
            end
            draw_gate!(8.72, y, LaTeXString("R_y(\\theta_{$k})"); fs = 9.0)
            draw_gate!(9.85, y, LaTeXString("R_z(\\phi_{$k})"); fs = 9.0)
        end

        # 测量换基框 V_m
        y_bot, y_top = y_pos[end] - 0.25, y_pos[1] + 0.25
        basis_pts = _rounded_rect_pts(x_basis, (y_bot + y_top) / 2, 1.24, y_top - y_bot, 0.12)
        poly!(ax, basis_pts; color = "#FFF7EA", strokecolor = "#C87A19", strokewidth = 1.3, linestyle = :dash)
        text!(ax, x_basis, (y_bot + y_top) / 2 + 0.20; text = "换基电路",
              align = (:center, :center), fontsize = 9.5, color = "#7A4608", font = :bold)
        text!(ax, x_basis, (y_bot + y_top) / 2 - 0.22; text = L"V_m",
              align = (:center, :center), fontsize = 11.5, color = "#7A4608")

        # 终端 Z 测量表盘符号
        t_arc = range(0.18 * pi, 0.82 * pi; length = 32)
        for k in 0:(n_qubits - 1)
            y = y_pos[k + 1]
            draw_gate!(x_meas, y, ""; w = 0.44, h = 0.35, fc = "#F5F5F5", ec = "#444444", r = 0.05)
            lines!(ax, x_meas .+ 0.12 .* cos.(t_arc), y - 0.06 .+ 0.12 .* sin.(t_arc);
                   color = C_SPINE, linewidth = 1.0)
            lines!(ax, [x_meas - 0.02, x_meas + 0.11], [y - 0.06, y + 0.09];
                   color = C_SPINE, linewidth = 1.0)
            scatter!(ax, [x_meas + 0.11], [y + 0.09]; color = C_SPINE, markersize = 3.2)
        end

        # 分隔虚线与顶部阶段标注
        vlines!(ax, [10.66]; color = "#888888", linewidth = 1.0, linestyle = :dot)
        y_lbl = y_top + 0.22
        text!(ax, 0.72, y_lbl; text = "制备 |+⟩", align = (:center, :bottom), fontsize = 10.5, color = C_QWC, font = :bold)
        text!(ax, 3.04, y_lbl; text = "第一轮 ℓ=0", align = (:center, :bottom), fontsize = 10.5, color = C_QWC, font = :bold)
        text!(ax, 6.37, y_lbl; text = "第二轮 ℓ=1", align = (:center, :bottom), fontsize = 10.5, color = C_QWC, font = :bold)
        text!(ax, 9.28, y_lbl; text = "局域旋转", align = (:center, :bottom), fontsize = 10.5, color = C_QWC, font = :bold)
        text!(ax, x_basis, y_lbl; text = "测量换基", align = (:center, :bottom), fontsize = 10.5, color = "#7A4608", font = :bold)
        text!(ax, x_meas, y_lbl; text = "Z 读出", align = (:center, :bottom), fontsize = 10.5, color = C_SPINE, font = :bold)

        xlims!(ax, -1.18, x_end + 0.12)
        ylims!(ax, y_bot - 0.15, y_top + 0.65)
        save_fig(fig, "fig1_brickwall_circuit"; fig_dir = fig_dir)
    end
end

"""图 2：全空间随机高权重哈密顿量（L=500, 1000）下五方案等预算（2e5 shots, T=200）对比。"""
function plot_fig2_highweight_comparison(; data_dir::AbstractString = DATA_DIR, fig_dir::AbstractString = FIG_DIR)
    unified_raw = JSON3.read(read(joinpath(data_dir, "exp_unified_results.json"), String))
    shadow_raw = JSON3.read(read(joinpath(data_dir, "exp_shadow_results.json"), String))
    unified = Dict(String(d["name"]) => d for d in unified_raw)
    shadow = Dict(String(d["name"]) => d for d in shadow_raw["scenarios"])

    names = ["random_500", "random_1000"]
    xlabels = [
        @sprintf("全空间随机\n(L=%d, w̄=%.2f)", Int(unified[n]["num_terms"]), Float64(unified[n]["mean_pauli_weight"]))
        for n in names
    ]

    with_theme(_paper_theme()) do
        fig = Figure(size = (1040, 380), figure_padding = (10, 12, 10, 10))
        xs = [1.0, 2.0]

        # ── (a) 互异测量电路数 ──
        ax0 = Axis(
            fig[1, 1];
            title = "(a) 确定性方案的测量电路数",
            ylabel = "互异测量电路数（组）",
            xticks = (xs, xlabels),
            yticks = [0, 250, 500, 750, 1000],
            limits = ((0.45, 2.55), (0.0, 1200.0)),
        )
        w0 = 0.23
        offs0 = [-w0, 0.0, w0]
        g_gc = [Float64(unified[n]["gc"]["num_groups"]) for n in names]
        g_qwc = [Float64(unified[n]["qwc"]["num_groups"]) for n in names]
        g_dr = [Float64(shadow[n]["derandomized"][1]["num_unique_bases"]) for n in names]
        red_pcts = [Float64(unified[n]["basis_reduction_pct"]) for n in names]

        for (off, vals, col) in ((offs0[1], g_gc, C_GC), (offs0[2], g_qwc, C_QWC), (offs0[3], g_dr, C_DERAND))
            barplot!(ax0, xs .+ off, vals; width = w0 * 0.88, color = col, strokecolor = "#222222", strokewidth = 0.65)
            for (x_i, v) in zip(xs .+ off, vals)
                text!(ax0, x_i, v + 18; text = string(Int(v)), align = (:center, :bottom),
                      fontsize = 9.0, font = :bold, color = "#222222")
            end
        end
        for i in 1:2
            text!(ax0, xs[i] + offs0[1], g_gc[i] + 100; text = @sprintf("-%.1f%%", red_pcts[i]),
                  align = (:center, :bottom), fontsize = 9.0, font = :bold, color = C_GC)
        end
        # 顶部提示框（完全避开 870 标注）
        note_pts = _rounded_rect_pts(1.5, 1105.0, 1.85, 115.0, 0.06)
        poly!(ax0, note_pts; color = "#FFF5F5", strokecolor = "#E5B4B6", strokewidth = 0.8)
        text!(ax0, 1.5, 1105.0; text = rich("随机 Pauli / Haar 各抽基 2×10", superscript("5"), " 次"),
              align = (:center, :center), fontsize = 8.8, color = C_HAAR)

        # ── (b) 逐项平均 RMSE & (c) 总期望 RMSE（对数纵轴，五方案并列） ──
        methods = [
            ("GC", C_GC),
            ("QWC（0 CNOT）", C_QWC),
            ("去随机化 Pauli（0 CNOT）", C_DERAND),
            ("随机 Pauli（200k×1）", C_PAULI),
            ("随机 Haar（200k×1）", C_HAAR),
        ]
        term_mat = Matrix{Float64}(undef, 2, 5)
        tot_mat = Matrix{Float64}(undef, 2, 5)
        for (i, n) in enumerate(names)
            u, s = unified[n], shadow[n]
            dr = s["derandomized"][1]
            pl = _get_nu_entry(s["random_pauli"], 200_000)
            hr = _get_nu_entry(s["random_haar"], 200_000)
            term_mat[i, :] = [
                Float64(u["gc"]["mean_term_rmse_on"]),
                Float64(u["qwc"]["mean_term_rmse_on"]),
                Float64(dr["mean_term_rmse"]),
                Float64(pl["mean_term_rmse"]),
                Float64(hr["mean_term_rmse"]),
            ]
            tot_mat[i, :] = [
                Float64(u["gc"]["total_rmse_on"]),
                Float64(u["qwc"]["total_rmse_on"]),
                Float64(dr["total_rmse"]),
                Float64(pl["total_rmse"]),
                Float64(hr["total_rmse"]),
            ]
        end

        w1 = 0.155
        offs1 = [(m - 3.0) * w1 for m in 1:5]

        ax1 = Axis(
            fig[1, 2];
            title = "(b) 逐项平均 RMSE 对比",
            ylabel = "逐项平均 RMSE（对数）",
            yscale = log10,
            xticks = (xs, xlabels),
            yticks = ([0.01, 0.02, 0.05, 0.1, 0.2, 0.4], ["0.01", "0.02", "0.05", "0.1", "0.2", "0.4"]),
            limits = ((0.45, 2.55), (0.01, 0.42)),
            yminorgridvisible = true,
            yminorgridcolor = (:gray50, 0.14),
            yminorgridstyle = :dash,
        )
        ax2 = Axis(
            fig[1, 3];
            title = "(c) 总期望估计 RMSE 对比",
            ylabel = "总期望 ⟨H⟩ RMSE（对数）",
            yscale = log10,
            xticks = (xs, xlabels),
            yticks = ([0.3, 0.5, 1.0, 2.0, 5.0, 10.0], ["0.3", "0.5", "1", "2", "5", "10"]),
            limits = ((0.45, 2.55), (0.22, 16.0)),
            yminorgridvisible = true,
            yminorgridcolor = (:gray50, 0.14),
            yminorgridstyle = :dash,
        )

        legend_elems = PolyElement[]
        legend_labels = String[]
        for (ax, mat, ymin, fmt, is_term) in (
            (ax1, term_mat, 0.01, "%.3f", true),
            (ax2, tot_mat, 0.22, "%.2f", false),
        )
            for (m_i, (m_lbl, m_col)) in enumerate(methods)
                barplot!(ax, xs .+ offs1[m_i], mat[:, m_i];
                         fillto = ymin, width = w1 * 0.88, color = m_col,
                         strokecolor = "#222222", strokewidth = 0.6)
                if is_term
                    push!(legend_elems, PolyElement(color = m_col, strokecolor = "#222222", strokewidth = 0.6))
                    push!(legend_labels, m_lbl)
                end
                for b_i in 1:2
                    val = mat[b_i, m_i]
                    dx = 0.0
                    ymul = 1.09
                    if is_term
                        if m_i == 2
                            dx = -0.025
                        elseif m_i == 3
                            ymul = 1.24
                        elseif m_i == 4
                            dx = -0.025
                        elseif m_i == 5
                            dx = 0.025
                        end
                    else
                        if m_i == 2
                            dx = -0.022
                        elseif m_i == 3
                            dx = 0.015; ymul = 1.18
                        elseif m_i == 4
                            dx = -0.020
                        elseif m_i == 5
                            dx = 0.020
                        end
                    end
                    lbl_txt = is_term ? @sprintf("%.3f", val) : @sprintf("%.2f", val)
                    text!(ax, xs[b_i] + offs1[m_i] + dx, val * ymul;
                          text = lbl_txt, align = (:center, :bottom),
                          fontsize = is_term ? 7.4 : 8.0, font = :bold, color = "#222222")
                end
            end
        end

        Legend(fig[2, 1:3], legend_elems, legend_labels;
               orientation = :horizontal, framevisible = false, labelsize = 9.8, colgap = 14)
        colgap!(fig.layout, 18)
        rowgap!(fig.layout, 8)
        save_fig(fig, "fig2_highweight_comparison"; fig_dir = fig_dir)
    end
end

"""图 3：随机 1+2-body 局域低权重哈密顿量（L=100）下五方案等预算（2e5 shots, T=200）对比。"""
function plot_fig3_local_comparison(; data_dir::AbstractString = DATA_DIR, fig_dir::AbstractString = FIG_DIR)
    unified_raw = JSON3.read(read(joinpath(data_dir, "exp_unified_results.json"), String))
    shadow_raw = JSON3.read(read(joinpath(data_dir, "exp_shadow_results.json"), String))
    u_loc = Dict(String(d["name"]) => d for d in unified_raw)["local_12body"]
    s_loc = Dict(String(d["name"]) => d for d in shadow_raw["scenarios"])["local_12body"]

    dr = s_loc["derandomized"][1]
    pl_200k = _get_nu_entry(s_loc["random_pauli"], 200_000)
    hr_200k = _get_nu_entry(s_loc["random_haar"], 200_000)

    bar_labels = [
        "QWC\n($(Int(u_loc["qwc"]["num_groups"]))基)",
        "GC\n($(Int(u_loc["gc"]["num_groups"]))基)",
        "去随机化\n($(Int(dr["num_unique_bases"]))基)",
        "随机Pauli\n(200k×1)",
        "随机Haar\n(200k×1)",
    ]
    bar_colors = [C_QWC, C_GC, C_DERAND, C_PAULI, C_HAAR]
    term_vals = [
        Float64(u_loc["qwc"]["mean_term_rmse_on"]),
        Float64(u_loc["gc"]["mean_term_rmse_on"]),
        Float64(dr["mean_term_rmse"]),
        Float64(pl_200k["mean_term_rmse"]),
        Float64(hr_200k["mean_term_rmse"]),
    ]
    tot_vals = [
        Float64(u_loc["qwc"]["total_rmse_on"]),
        Float64(u_loc["gc"]["total_rmse_on"]),
        Float64(dr["total_rmse"]),
        Float64(pl_200k["total_rmse"]),
        Float64(hr_200k["total_rmse"]),
    ]

    with_theme(_paper_theme()) do
        fig = Figure(size = (1040, 390), figure_padding = (10, 12, 10, 10))
        xb = collect(1.0:5.0)

        for (col_idx, vals, ylabel, title, ymax) in (
            (1, term_vals, "逐项平均 RMSE", "(a) 逐项平均 RMSE 对比", 0.0082),
            (2, tot_vals, "总期望 ⟨H⟩ RMSE", "(b) 总期望估计 RMSE 对比", 0.086),
        )
            ax = Axis(
                fig[1, col_idx];
                title = title,
                ylabel = ylabel,
                xticks = (xb, bar_labels),
                xticklabelsize = 8.8,
                limits = ((0.35, 5.65), (0.0, ymax)),
            )
            barplot!(ax, xb, vals; width = 0.58, color = bar_colors, strokecolor = "#222222", strokewidth = 0.65)
            for (x_i, v) in zip(xb, vals)
                text!(ax, x_i, v + ymax * 0.024; text = @sprintf("%.4f", v),
                      align = (:center, :bottom), fontsize = 8.4, font = :bold, color = "#222222")
            end
        end

        # ── (c) 测量基数与总期望误差折中曲线 ──
        nus = [Float64(e["num_settings"]) for e in s_loc["random_haar"]]
        p_tot = [Float64(e["total_rmse"]) for e in s_loc["random_pauli"]]
        h_tot = [Float64(e["total_rmse"]) for e in s_loc["random_haar"]]

        q_nu = Float64(u_loc["qwc"]["num_groups"])
        g_nu = Float64(u_loc["gc"]["num_groups"])
        d_nu = Float64(dr["num_unique_bases"])
        q_tot = Float64(u_loc["qwc"]["total_rmse_on"])
        g_tot = Float64(u_loc["gc"]["total_rmse_on"])
        d_tot = Float64(dr["total_rmse"])

        ax2 = Axis(
            fig[1, 3];
            title = "(c) 测量基数与总期望误差",
            xlabel = "测量基数（随机方案按抽基次数计）",
            ylabel = "总期望估计 RMSE（对数）",
            xscale = log10,
            yscale = log10,
            yticks = ([0.05, 0.1, 0.2, 0.5, 1.0], ["0.05", "0.1", "0.2", "0.5", "1.0"]),
            limits = ((5.5, 420_000.0), (0.033, 1.0)),
            xgridvisible = true,
            xgridstyle = :dash,
            xgridcolor = (:gray50, 0.25),
            xminorgridvisible = true,
            xminorgridstyle = :dash,
            xminorgridcolor = (:gray50, 0.12),
            yminorgridvisible = true,
            yminorgridstyle = :dash,
            yminorgridcolor = (:gray50, 0.12),
        )

        l_p = lines!(ax2, nus, p_tot; color = C_PAULI, linewidth = 2.0, label = "随机 Pauli（N_U×N_M = 2×10⁵）")
        scatter!(ax2, nus, p_tot; color = C_PAULI, marker = :circle, markersize = 7.5)
        l_h = lines!(ax2, nus, h_tot; color = C_HAAR, linewidth = 2.0, linestyle = :dash, label = "随机 Haar（N_U×N_M = 2×10⁵）")
        scatter!(ax2, nus, h_tot; color = C_HAAR, marker = :rect, markersize = 7.2)

        hlines!(ax2, [q_tot]; color = (C_QWC, 0.8), linestyle = :dot, linewidth = 1.3)
        s_q = scatter!(ax2, [q_nu], [q_tot]; marker = :utriangle, markersize = 11.5, color = C_QWC,
                       strokecolor = "#111111", strokewidth = 0.8, label = "QWC（$(Int(q_nu)) 电路，0 CNOT）")
        s_g = scatter!(ax2, [g_nu], [g_tot]; marker = :dtriangle, markersize = 11.5, color = C_GC,
                       strokecolor = "#111111", strokewidth = 0.8, label = "GC（$(Int(g_nu)) 电路）")
        hlines!(ax2, [d_tot]; color = (C_DERAND, 0.85), linestyle = :dashdot, linewidth = 1.3)
        s_d = scatter!(ax2, [d_nu], [d_tot]; marker = :star5, markersize = 14.5, color = C_DERAND,
                       strokecolor = "#111111", strokewidth = 0.7, label = "去随机化 Pauli（$(Int(d_nu)) 电路，0 CNOT）")

        text!(ax2, nus[1] * 1.25, p_tot[1] * 1.06; text = @sprintf("%.3f", p_tot[1]),
              align = (:left, :bottom), fontsize = 8.6, font = :bold, color = C_PAULI)
        text!(ax2, nus[end] * 0.82, p_tot[end] * 1.15; text = @sprintf("%.4f", p_tot[end]),
              align = (:right, :bottom), fontsize = 8.6, font = :bold, color = C_PAULI)
        text!(ax2, nus[end] * 0.82, h_tot[end] * 0.82; text = @sprintf("%.4f", h_tot[end]),
              align = (:right, :top), fontsize = 8.6, font = :bold, color = C_HAAR)
        text!(ax2, q_nu * 1.25, q_tot * 0.84; text = @sprintf("%.4f", q_tot),
              align = (:left, :top), fontsize = 8.6, font = :bold, color = C_QWC)
        text!(ax2, d_nu * 1.25, d_tot * 0.82; text = @sprintf("%.4f", d_tot),
              align = (:left, :top), fontsize = 8.6, font = :bold, color = "#B45309")

        Legend(
            fig[2, 1:3],
            [
                [LineElement(color = C_PAULI, linewidth = 2.0), MarkerElement(color = C_PAULI, marker = :circle, markersize = 7)],
                [LineElement(color = C_HAAR, linewidth = 2.0, linestyle = :dash), MarkerElement(color = C_HAAR, marker = :rect, markersize = 7)],
                MarkerElement(color = C_QWC, marker = :utriangle, markersize = 10, strokecolor = "#111111", strokewidth = 0.8),
                MarkerElement(color = C_GC, marker = :dtriangle, markersize = 10, strokecolor = "#111111", strokewidth = 0.8),
                MarkerElement(color = C_DERAND, marker = :star5, markersize = 12, strokecolor = "#111111", strokewidth = 0.7),
            ],
            [
                rich("随机 Pauli（N", subscript("U"), "×N", subscript("M"), " = 2×10", superscript("5"), "）"),
                rich("随机 Haar（N", subscript("U"), "×N", subscript("M"), " = 2×10", superscript("5"), "）"),
                "QWC（$(Int(q_nu)) 电路，0 CNOT）",
                "GC（$(Int(g_nu)) 电路）",
                "去随机化 Pauli（$(Int(d_nu)) 电路，0 CNOT）",
            ];
            orientation = :horizontal, nbanks = 2, framevisible = false, labelsize = 9.3, colgap = 18, rowgap = 3,
        )
        colgap!(fig.layout, 18)
        rowgap!(fig.layout, 8)
        save_fig(fig, "fig3_local_comparison"; fig_dir = fig_dir)
    end
end

"""图 4、5 共用实测 RMSE 的坐标和样式，仅替换 QWC 方案。"""
function _plot_scaling_rmse(
    json_path::AbstractString,
    qwc_key::String,
    qwc_label::String,
    stem::String;
    data_dir::AbstractString = DATA_DIR,
    fig_dir::AbstractString = FIG_DIR,
)
    raw = JSON3.read(read(json_path, String))
    rows = raw["scaling"]
    ns = [Float64(r["num_qubits"]) for r in rows]
    xlabels = ["$(Int(r["num_qubits"]))\n($(Int(r["num_terms"])))" for r in rows]

    budget = Int(raw["meta"]["total_budget"])
    budget_tag = Dict(21 => "21", 200 => "200", 20_000 => "20k", 200_000 => "200k")[budget]
    series = [
        (qwc_key, qwc_label, C_QWC, :utriangle, :solid, 8.5),
        ("derandomized_m100", "去随机化 Pauli", C_DERAND, :star5, :solid, 11.5),
        ("random_pauli_$(budget_tag)x1", "随机 Pauli", C_PAULI, :circle, :dash, 7.0),
        ("random_haar_$(budget_tag)x1", "随机 Haar", C_HAAR, :rect, :dot, 6.8),
    ]

    bound = sqrt(9.0 / budget)
    ref_rows = if qwc_key == "qwc"
        rows
    else
        JSON3.read(read(joinpath(data_dir, "exp_qwc_mps_scaling.json"), String))["scaling"]
    end
    max_total = max(
        maximum(Float64(r[m]["total_rmse"]) for r in rows for (m, _...) in series),
        maximum(Float64(r["qwc"]["total_rmse"]) for r in ref_rows),
    )

    with_theme(_paper_theme()) do
        fig = Figure(size = (880, 340), figure_padding = (10, 12, 10, 10))

        ax_term = Axis(
            fig[1, 1];
            title = "(a) 逐项平均 RMSE",
            xlabel = "量子比特数 n（哈密顿量项数 L）",
            xticks = (ns, xlabels),
            limits = ((ns[1] - 4.5, ns[end] + 4.5), (0.70 * bound, 1.09 * bound)),
        )
        ax_tot = Axis(
            fig[1, 2];
            title = "(b) 总期望 RMSE",
            xlabel = "量子比特数 n（哈密顿量项数 L）",
            xticks = (ns, xlabels),
            limits = ((ns[1] - 4.5, ns[end] + 4.5), (0.0, 1.12 * max_total)),
        )

        hlines!(ax_term, [bound]; color = C_GRAY, linestyle = :dashdot, linewidth = 1.2)
        text!(ax_term, ns[1] - 2.5, bound * 1.015; text = rich("两体项参考线 3/√N", subscript("tot")),
              align = (:left, :bottom), fontsize = 9.2, color = C_GRAY)

        leg_elems = Any[]
        leg_labels = String[]
        for (ax, key, is_first) in ((ax_term, "mean_term_rmse", true), (ax_tot, "total_rmse", false))
            for (method, label, col, mk, ls, msz) in series
                vals = [Float64(r[method][key]) for r in rows]
                hw = [1.96 * Float64(r[method][key * "_se"]) for r in rows]
                errorbars!(ax, ns, vals, hw; color = col, whiskerwidth = 6.0, linewidth = 1.15)
                lines!(ax, ns, vals; color = col, linestyle = ls, linewidth = 1.8)
                scatter!(ax, ns, vals; color = col, marker = mk, markersize = msz)
                if is_first
                    push!(leg_elems, [
                        LineElement(color = col, linestyle = ls, linewidth = 1.8),
                        MarkerElement(color = col, marker = mk, markersize = msz),
                    ])
                    push!(leg_labels, label)
                end
            end
        end

        Legend(fig[2, 1:2], leg_elems, leg_labels;
               orientation = :horizontal, framevisible = false, labelsize = 10.2, colgap = 20)
        colgap!(fig.layout, 24)
        rowgap!(fig.layout, 8)
        save_fig(fig, stem; fig_dir = fig_dir)
    end
end

function plot_fig4_mps_scaling(; data_dir::AbstractString = DATA_DIR, fig_dir::AbstractString = FIG_DIR)
    _plot_scaling_rmse(
        joinpath(data_dir, "exp_qwc_mps_scaling.json"),
        "qwc", "QWC", "fig4_mps_scaling";
        data_dir = data_dir, fig_dir = fig_dir,
    )
end

function plot_fig5_joint_qwc(; data_dir::AbstractString = DATA_DIR, fig_dir::AbstractString = FIG_DIR)
    _plot_scaling_rmse(
        joinpath(data_dir, "exp_joint_qwc.json"),
        "joint_qwc", "联合 QWC", "fig5_joint_qwc";
        data_dir = data_dir, fig_dir = fig_dir,
    )
end

function plot_all_figures(; data_dir::AbstractString = DATA_DIR, fig_dir::AbstractString = FIG_DIR)
    plot_fig1_brickwall_circuit(; fig_dir = fig_dir)
    plot_fig2_highweight_comparison(; data_dir = data_dir, fig_dir = fig_dir)
    plot_fig3_local_comparison(; data_dir = data_dir, fig_dir = fig_dir)
    if isfile(joinpath(data_dir, "exp_qwc_mps_scaling.json"))
        plot_fig4_mps_scaling(; data_dir = data_dir, fig_dir = fig_dir)
    end
    if isfile(joinpath(data_dir, "exp_joint_qwc.json"))
        plot_fig5_joint_qwc(; data_dir = data_dir, fig_dir = fig_dir)
    end
end

end # module Plotting
