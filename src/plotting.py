"""使用 matplotlib 绘制论文全部矢量图（输出 PDF 与 PNG 预览到 figs/ 目录）。"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch
import numpy as np

# 统一出版级排版配置
mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": [
            "Noto Sans CJK SC",
            "Noto Sans CJK JP",
            "Noto Serif CJK JP",
            "Droid Sans Fallback",
            "DejaVu Sans",
        ],
        "axes.unicode_minus": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "mathtext.fontset": "stix",
        "axes.linewidth": 0.8,
        "axes.edgecolor": "#333333",
        "xtick.color": "#222222",
        "ytick.color": "#222222",
        "text.color": "#1A1A1A",
    }
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = REPO_ROOT / "data" / "exp_unified_results.json"
FIG_DIR = REPO_ROOT / "figs"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# 统一配色方案
C_QWC = "#2B5B84"       # 深海蓝：QWC（关闭复用 / 基线）
C_QWC_LIGHT = "#6CA0C9" # 浅蓝：QWC（开启复用）
C_GC = "#1B7F5C"        # 松石绿：GC（关闭复用 / 基线）
C_GC_LIGHT = "#5AB894"  # 浅绿：GC（开启复用）
C_ACCENT = "#C44E52"    # 强调红
C_GRAY = "#666666"


def save_fig(fig: plt.Figure, stem: str) -> None:
    pdf_path = FIG_DIR / f"{stem}.pdf"
    png_path = FIG_DIR / f"{stem}.png"
    fig.savefig(pdf_path, bbox_inches="tight", dpi=300)
    fig.savefig(png_path, bbox_inches="tight", dpi=200)
    plt.close(fig)
    print(f"Saved: {pdf_path.name} / {png_path.name}")


def plot_fig1_brickwall_circuit() -> None:
    """图 1：10 比特一维砖墙纠缠初态制备线路与后接换基测量结构。"""
    fig, ax = plt.subplots(figsize=(8.6, 4.1))
    ax.set_aspect("equal")

    n = 10
    dy = 0.56
    ys = [-k * dy for k in range(n)]

    x_start = 0.0
    x_ry1 = 1.15
    x_cx1 = 2.55
    x_cx2 = 3.55
    x_rz = 4.95
    x_ry2 = 6.35
    x_sep = 7.25
    x_v = 8.35
    x_meas = 9.75
    x_end = 10.25

    # 水平量子线与初态标签
    for k, y in enumerate(ys):
        ax.plot([x_start, x_end], [y, y], color="#3A3A3A", lw=0.95, zorder=1)
        ax.text(
            x_start - 0.14,
            y,
            rf"$q_{{{k}}}\;|0\rangle$",
            ha="right",
            va="center",
            fontsize=8.5,
        )

    def draw_gate(cx: float, cy: float, label: str, w: float = 0.96, h: float = 0.36,
                  fc: str = "#EAF2F8", ec: str = C_QWC) -> None:
        box = FancyBboxPatch(
            (cx - w / 2, cy - h / 2),
            w,
            h,
            boxstyle="round,pad=0.02,rounding_size=0.06",
            facecolor=fc,
            edgecolor=ec,
            linewidth=0.85,
            zorder=3,
        )
        ax.add_patch(box)
        ax.text(cx, cy, label, ha="center", va="center", fontsize=7.8, zorder=4)

    def draw_cnot(cx: float, ctrl_k: int, tgt_k: int) -> None:
        y_c, y_t = ys[ctrl_k], ys[tgt_k]
        r_t = 0.14
        ax.plot([cx, cx], [y_c, y_t], color=C_QWC, lw=1.05, zorder=2)
        ax.add_patch(Circle((cx, y_c), 0.062, facecolor=C_QWC, edgecolor=C_QWC, zorder=4))
        ax.add_patch(Circle((cx, y_t), r_t, facecolor="white", edgecolor=C_QWC, lw=1.0, zorder=4))
        ax.plot([cx - r_t, cx + r_t], [y_t, y_t], color=C_QWC, lw=0.95, zorder=5)
        ax.plot([cx, cx], [y_t - r_t, y_t + r_t], color=C_QWC, lw=0.95, zorder=5)

    for k, y in enumerate(ys):
        draw_gate(x_ry1, y, rf"$R_y(\theta_{{{k}}})$")
        draw_gate(x_rz, y, rf"$R_z(\phi_{{{k}}})$", fc="#EDF6F2", ec=C_GC)
        draw_gate(x_ry2, y, rf"$R_y(\psi_{{{k}}})$")

    for k in range(0, n - 1, 2):
        draw_cnot(x_cx1, k, k + 1)
    for k in range(1, n - 1, 2):
        draw_cnot(x_cx2, k, k + 1)

    # 分隔虚线
    y_top = ys[0] + 0.42
    y_bot = ys[-1] - 0.38
    ax.plot([x_sep, x_sep], [y_bot, y_top], color="#888888", lw=0.9, ls="--", zorder=2)

    # 换基电路 V 模块
    v_w = 1.25
    v_h = abs(ys[-1] - ys[0]) + 0.38
    v_yc = 0.5 * (ys[0] + ys[-1])
    v_box = FancyBboxPatch(
        (x_v - v_w / 2, v_yc - v_h / 2),
        v_w,
        v_h,
        boxstyle="round,pad=0.02,rounding_size=0.10",
        facecolor="#F2F4F7",
        edgecolor="#444444",
        linewidth=1.0,
        zorder=3,
    )
    ax.add_patch(v_box)
    ax.text(
        x_v,
        v_yc,
        "换基\n电路\n$V$",
        ha="center",
        va="center",
        fontsize=9.5,
        fontweight="medium",
        zorder=4,
    )

    # Z 基读出
    for y in ys:
        draw_gate(x_meas, y, r"$Z$", w=0.46, h=0.36, fc="#FFF8E7", ec="#B07D2B")

    # 顶部区域标注
    ax.text(
        0.5 * (x_start + x_sep),
        y_top + 0.24,
        r"浅层初态制备 $U_{\mathrm{prep}}$（深度 $5$，$9$ 个 $\mathrm{CNOT}$）",
        ha="center",
        va="bottom",
        fontsize=9.2,
        color="#333333",
        fontweight="bold",
    )
    ax.text(
        0.5 * (x_sep + x_end),
        y_top + 0.24,
        "QWC / GC 换基与读出",
        ha="center",
        va="bottom",
        fontsize=9.2,
        color="#333333",
        fontweight="bold",
    )

    ax.set_xlim(-1.05, x_end + 0.2)
    ax.set_ylim(y_bot - 0.12, y_top + 0.62)
    ax.axis("off")
    save_fig(fig, "fig1_brickwall_circuit")


def plot_fig2_qwc_vs_gc() -> None:
    """图 2：两类 10 比特哈密顿量（全空间随机 L=500/1000 与全连接 1+2-body L=435）下
    QWC 与 GC 的测量基数与等预算 RMSE（关复用）对比。"""
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    labels = [
        "全空间随机\n($L=500$)",
        "全空间随机\n($L=1000$)",
        "1+2-body\n($L=435$)",
    ]
    x = np.arange(len(labels))
    w = 0.30
    gap = 0.045

    qwc_groups = [d["qwc"]["num_groups"] for d in data]
    gc_groups = [d["gc"]["num_groups"] for d in data]
    red_pcts = [d["basis_reduction_pct"] for d in data]

    qwc_rmse = [d["qwc"]["total_rmse_off"] for d in data]
    gc_rmse = [d["gc"]["total_rmse_off"] for d in data]
    rmse_gains = [q / g for q, g in zip(qwc_rmse, gc_rmse)]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.6))
    fig.subplots_adjust(wspace=0.28)

    # 左子图：测量基数
    b1 = ax1.bar(
        x - w / 2 - gap,
        qwc_groups,
        width=w,
        color=C_QWC,
        label="QWC（0 CNOT）",
        zorder=3,
    )
    b2 = ax1.bar(
        x + w / 2 + gap,
        gc_groups,
        width=w,
        color=C_GC,
        label="GC（随机均 29~30 / 局域均 8 CNOT）",
        zorder=3,
    )
    ax1.set_title("(a) 所需测量基数（组）", fontsize=10, fontweight="bold", pad=10)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.8)
    ax1.set_xlim(-0.55, 2.70)
    ax1.set_ylim(0, 675)
    ax1.set_ylabel("测量基组数", fontsize=9)
    ax1.grid(axis="y", ls="--", alpha=0.35, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    for rect, val in zip(b1, qwc_groups):
        ax1.text(
            rect.get_x() + rect.get_width() / 2,
            val + 12,
            f"{val}",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )
    for rect, val, pct in zip(b2, gc_groups, red_pcts):
        cx = rect.get_x() + rect.get_width() / 2
        ax1.text(cx, val + 12, f"{val}", ha="center", va="bottom", fontsize=8.5)
        ax1.text(
            cx + 0.02,
            val + 64,
            f"$-{pct:.1f}\\%$",
            ha="center",
            va="bottom",
            fontsize=8.1,
            fontweight="bold",
            color=C_GC,
        )

    # 右子图：等预算 RMSE（关复用）
    b3 = ax2.bar(x - w / 2 - gap, qwc_rmse, width=w, color=C_QWC, zorder=3)
    b4 = ax2.bar(x + w / 2 + gap, gc_rmse, width=w, color=C_GC, zorder=3)
    ax2.set_title(
        r"(b) 等预算（$2\times 10^5$ shots，关复用）总期望 RMSE",
        fontsize=10,
        fontweight="bold",
        pad=10,
    )
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.8)
    ax2.set_xlim(-0.55, 2.55)
    ax2.set_ylim(0, 2.35)
    ax2.set_ylabel(r"总期望 $\widehat{\langle H\rangle}$ 的 RMSE", fontsize=9)
    ax2.grid(axis="y", ls="--", alpha=0.35, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    for rect, val in zip(b3, qwc_rmse):
        ax2.text(
            rect.get_x() + rect.get_width() / 2,
            val + 0.04,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )
    for idx, (rect, val, gain) in enumerate(zip(b4, gc_rmse, rmse_gains)):
        cx = rect.get_x() + rect.get_width() / 2
        ax2.text(cx, val + 0.04, f"{val:.3f}", ha="center", va="bottom", fontsize=8.5)
        if gain >= 1.15:
            tag = f"↓{gain:.2f}×"
            col = C_GC
        else:
            tag = "相近"
            col = C_GRAY
        ax2.text(
            cx + 0.02,
            val + 0.22,
            tag,
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
            color=col,
        )

    handles, leg_labels = ax1.get_legend_handles_labels()
    fig.legend(
        handles,
        leg_labels,
        loc="lower center",
        ncol=2,
        frameon=False,
        fontsize=9,
        bbox_to_anchor=(0.5, -0.10),
    )
    save_fig(fig, "fig2_qwc_vs_gc")


def plot_fig3_shot_reuse() -> None:
    """图 3：跨组数据复用实验完整对比（上排 3 格：复用倍率 + 1+2-body 逐项/总 RMSE；
    下排 2 格：全空间随机 L=500/1000 逐项/总 RMSE）。"""
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    r500, r1000, loc_d = data[0], data[1], data[2]

    fig = plt.figure(figsize=(10.2, 6.55))
    gs_top = fig.add_gridspec(1, 3, top=0.94, bottom=0.56, left=0.07, right=0.98,
                              wspace=0.38, width_ratios=[1.30, 1.0, 1.0])
    gs_bot = fig.add_gridspec(1, 2, top=0.42, bottom=0.11, left=0.07, right=0.98,
                              wspace=0.26)

    ax1 = fig.add_subplot(gs_top[0, 0])
    ax2 = fig.add_subplot(gs_top[0, 1])
    ax3 = fig.add_subplot(gs_top[0, 2])
    ax4 = fig.add_subplot(gs_bot[0, 0])
    ax5 = fig.add_subplot(gs_bot[0, 1])

    # ---- 子图 (a): 三实例的平均有效采样复用倍率 ----
    x1 = np.arange(3)
    w1 = 0.29
    gap1 = 0.045
    qwc_reuse = [d["qwc"]["mean_reuse_factor"] for d in data]
    gc_reuse = [d["gc"]["mean_reuse_factor"] for d in data]
    qwc_max = [d["qwc"]["max_reuse_factor"] for d in data]
    gc_max = [d["gc"]["max_reuse_factor"] for d in data]

    b_a1 = ax1.bar(x1 - w1 / 2 - gap1, qwc_reuse, width=w1, color=C_QWC, zorder=3)
    b_a2 = ax1.bar(x1 + w1 / 2 + gap1, gc_reuse, width=w1, color=C_GC, zorder=3)
    ax1.axhline(1.0, color="#999999", lw=0.85, ls=":", zorder=2)
    ax1.set_title("(a) 平均有效采样复用倍率", fontsize=9.5, fontweight="bold", pad=8)
    ax1.set_xticks(x1)
    ax1.set_xticklabels(
        ["随机\n($L=500$)", "随机\n($L=1000$)", "1+2-body\n($L=435$)"],
        fontsize=8.2,
    )
    ax1.set_xlim(-0.55, 2.70)
    ax1.set_ylim(0, 5.25)
    ax1.set_ylabel("平均复用倍率", fontsize=8.6)
    ax1.grid(axis="y", ls="--", alpha=0.35, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    for i, (rect, val, mx) in enumerate(zip(b_a1, qwc_reuse, qwc_max)):
        cx = rect.get_x() + rect.get_width() / 2 + (-0.03 if i < 2 else 0.0)
        lbl = f"{val:.2f}×\n(max {mx:.0f}×)" if i == 2 else f"{val:.2f}×"
        ax1.text(
            cx,
            val + 0.10,
            lbl,
            ha="center",
            va="bottom",
            fontsize=6.9 if i == 2 else 7.5,
            color=C_QWC,
            fontweight="bold",
            linespacing=1.15,
        )
    for i, (rect, val, mx) in enumerate(zip(b_a2, gc_reuse, gc_max)):
        cx = rect.get_x() + rect.get_width() / 2 + (0.04 if i < 2 else 0.09)
        lbl = f"{val:.2f}×\n(max {mx:.0f}×)" if i == 2 else f"{val:.2f}×"
        ax1.text(
            cx,
            val + 0.10,
            lbl,
            ha="center",
            va="bottom",
            fontsize=6.9 if i == 2 else 7.5,
            color=C_GC,
            fontweight="bold",
            linespacing=1.15,
        )

    # ---- 子图 (b): 局域 1+2-body 逐项平均 RMSE（关 vs 开） ----
    x2 = np.arange(2)
    w = 0.29
    gap = 0.055
    off_term = [loc_d["qwc"]["mean_term_rmse_off"], loc_d["gc"]["mean_term_rmse_off"]]
    on_term = [loc_d["qwc"]["mean_term_rmse_on"], loc_d["gc"]["mean_term_rmse_on"]]
    term_gains = [loc_d["qwc"]["term_rmse_gain"], loc_d["gc"]["term_rmse_gain"]]

    t1 = ax2.bar(x2 - w / 2 - gap, off_term, width=w, color="#7A8B99", zorder=3)
    t2 = ax2.bar(x2 + w / 2 + gap, on_term, width=w, color=[C_QWC, C_GC], zorder=3)
    ax2.set_title("(b) 1+2-body 逐项平均 RMSE", fontsize=9.5, fontweight="bold", pad=8)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(["QWC\n(33 组)", "GC\n(22 组)"], fontsize=8.4)
    ax2.set_xlim(-0.55, 1.55)
    ax2.set_ylim(0, 0.0155)
    ax2.set_ylabel(r"单项平均 $\overline{\mathrm{RMSE}}_P$", fontsize=8.6)
    ax2.grid(axis="y", ls="--", alpha=0.35, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    for rect, val in zip(t1, off_term):
        ax2.text(
            rect.get_x() + rect.get_width() / 2,
            val + 0.00025,
            f"{val:.4f}",
            ha="center",
            va="bottom",
            fontsize=7.6,
            color="#444444",
        )
    for rect, val, g, col in zip(t2, on_term, term_gains, [C_QWC, C_GC]):
        cx = rect.get_x() + rect.get_width() / 2
        ax2.text(
            cx,
            val + 0.00025,
            f"{val:.4f}",
            ha="center",
            va="bottom",
            fontsize=7.6,
            color=col,
            fontweight="bold",
        )
        ax2.text(
            cx + 0.02,
            val + 0.00145,
            f"↓{g:.2f}×",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
            color=col,
        )

    # ---- 子图 (c): 局域 1+2-body 总期望 RMSE（关 vs 开） ----
    off_tot = [loc_d["qwc"]["total_rmse_off"], loc_d["gc"]["total_rmse_off"]]
    on_tot = [loc_d["qwc"]["total_rmse_on"], loc_d["gc"]["total_rmse_on"]]
    tot_gains = [loc_d["qwc"]["total_rmse_gain"], loc_d["gc"]["total_rmse_gain"]]

    s1 = ax3.bar(x2 - w / 2 - gap, off_tot, width=w, color="#7A8B99", zorder=3)
    s2 = ax3.bar(x2 + w / 2 + gap, on_tot, width=w, color=[C_QWC, C_GC], zorder=3)
    ax3.set_title(
        r"(c) 1+2-body 总期望 $\widehat{\langle H\rangle}$ RMSE",
        fontsize=9.5,
        fontweight="bold",
        pad=8,
    )
    ax3.set_xticks(x2)
    ax3.set_xticklabels(["QWC\n(33 组)", "GC\n(22 组)"], fontsize=8.4)
    ax3.set_xlim(-0.55, 1.55)
    ax3.set_ylim(0, 0.365)
    ax3.set_ylabel("总期望 RMSE", fontsize=8.6)
    ax3.grid(axis="y", ls="--", alpha=0.35, zorder=0)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)

    for rect, val in zip(s1, off_tot):
        ax3.text(
            rect.get_x() + rect.get_width() / 2,
            val + 0.006,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=7.8,
            color="#444444",
        )
    for rect, val, g, col in zip(s2, on_tot, tot_gains, [C_QWC, C_GC]):
        cx = rect.get_x() + rect.get_width() / 2
        ax3.text(
            cx,
            val + 0.006,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=7.8,
            color=col,
            fontweight="bold",
        )
        ax3.text(
            cx + 0.02,
            val + 0.034,
            f"↓{g:.2f}×",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
            color=col,
        )

    # ---- 子图 (d): 全空间随机 (L=500, 1000) 逐项平均 RMSE（关 vs 开） ----
    x_rand = np.array([0.0, 0.95, 2.25, 3.20])
    w_r = 0.30
    gap_r = 0.035
    rand_cols = [C_QWC, C_GC, C_QWC, C_GC]

    rand_term_off = [
        r500["qwc"]["mean_term_rmse_off"],
        r500["gc"]["mean_term_rmse_off"],
        r1000["qwc"]["mean_term_rmse_off"],
        r1000["gc"]["mean_term_rmse_off"],
    ]
    rand_term_on = [
        r500["qwc"]["mean_term_rmse_on"],
        r500["gc"]["mean_term_rmse_on"],
        r1000["qwc"]["mean_term_rmse_on"],
        r1000["gc"]["mean_term_rmse_on"],
    ]

    b_d1 = ax4.bar(x_rand - w_r / 2 - gap_r, rand_term_off, width=w_r, color="#7A8B99", zorder=3)
    b_d2 = ax4.bar(x_rand + w_r / 2 + gap_r, rand_term_on, width=w_r, color=rand_cols, zorder=3)
    ax4.axvline(1.60, color="#CCCCCC", lw=0.9, ls="--", zorder=1)
    ax4.set_title(
        r"(d) 全空间随机逐项平均 $\overline{\mathrm{RMSE}}_P$（关 vs 开）",
        fontsize=9.5,
        fontweight="bold",
        pad=8,
    )
    ax4.set_xticks(x_rand)
    ax4.set_xticklabels(
        ["QWC\n($L=500$)", "GC\n($L=500$)", "QWC\n($L=1000$)", "GC\n($L=1000$)"],
        fontsize=8.3,
    )
    ax4.set_xlim(-0.55, 3.75)
    ax4.set_ylim(0, 0.065)
    ax4.set_ylabel(r"单项平均 $\overline{\mathrm{RMSE}}_P$", fontsize=8.6)
    ax4.grid(axis="y", ls="--", alpha=0.35, zorder=0)
    ax4.spines["top"].set_visible(False)
    ax4.spines["right"].set_visible(False)

    for rect, val in zip(b_d1, rand_term_off):
        ax4.text(
            rect.get_x() + rect.get_width() / 2 - 0.04,
            val + 0.0012,
            f"{val:.4f}",
            ha="center",
            va="bottom",
            fontsize=7.2,
            color="#555555",
        )
    for rect, val, col in zip(b_d2, rand_term_on, rand_cols):
        ax4.text(
            rect.get_x() + rect.get_width() / 2 + 0.04,
            val + 0.0012,
            f"{val:.4f}",
            ha="center",
            va="bottom",
            fontsize=7.2,
            color=col,
            fontweight="bold",
        )

    tg_500 = r500["qwc"]["mean_term_rmse_on"] / r500["gc"]["mean_term_rmse_on"]
    tg_1000 = r1000["qwc"]["mean_term_rmse_on"] / r1000["gc"]["mean_term_rmse_on"]
    ax4.text(
        x_rand[1],
        max(rand_term_off[1], rand_term_on[1]) + 0.0085,
        f"开复用后\nGC 仍低 {tg_500:.2f}×",
        ha="center",
        va="bottom",
        fontsize=7.6,
        fontweight="bold",
        color=C_GC,
        linespacing=1.2,
    )
    ax4.text(
        x_rand[3],
        max(rand_term_off[3], rand_term_on[3]) + 0.0085,
        f"开复用后\nGC 仍低 {tg_1000:.2f}×",
        ha="center",
        va="bottom",
        fontsize=7.6,
        fontweight="bold",
        color=C_GC,
        linespacing=1.2,
    )

    # ---- 子图 (e): 全空间随机 (L=500, 1000) 总期望 RMSE（关 vs 开） ----
    rand_tot_off = [
        r500["qwc"]["total_rmse_off"],
        r500["gc"]["total_rmse_off"],
        r1000["qwc"]["total_rmse_off"],
        r1000["gc"]["total_rmse_off"],
    ]
    rand_tot_on = [
        r500["qwc"]["total_rmse_on"],
        r500["gc"]["total_rmse_on"],
        r1000["qwc"]["total_rmse_on"],
        r1000["gc"]["total_rmse_on"],
    ]

    b_e1 = ax5.bar(x_rand - w_r / 2 - gap_r, rand_tot_off, width=w_r, color="#7A8B99", zorder=3)
    b_e2 = ax5.bar(x_rand + w_r / 2 + gap_r, rand_tot_on, width=w_r, color=rand_cols, zorder=3)
    ax5.axvline(1.60, color="#CCCCCC", lw=0.9, ls="--", zorder=1)
    ax5.set_title(
        r"(e) 全空间随机总期望 $\widehat{\langle H\rangle}$ RMSE（关 vs 开）",
        fontsize=9.5,
        fontweight="bold",
        pad=8,
    )
    ax5.set_xticks(x_rand)
    ax5.set_xticklabels(
        ["QWC\n($L=500$)", "GC\n($L=500$)", "QWC\n($L=1000$)", "GC\n($L=1000$)"],
        fontsize=8.3,
    )
    ax5.set_xlim(-0.55, 3.75)
    ax5.set_ylim(0, 2.38)
    ax5.set_ylabel("总期望 RMSE", fontsize=8.6)
    ax5.grid(axis="y", ls="--", alpha=0.35, zorder=0)
    ax5.spines["top"].set_visible(False)
    ax5.spines["right"].set_visible(False)

    for rect, val in zip(b_e1, rand_tot_off):
        ax5.text(
            rect.get_x() + rect.get_width() / 2 - 0.03,
            val + 0.04,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=7.3,
            color="#555555",
        )
    for rect, val, col in zip(b_e2, rand_tot_on, rand_cols):
        ax5.text(
            rect.get_x() + rect.get_width() / 2 + 0.03,
            val + 0.04,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=7.3,
            color=col,
            fontweight="bold",
        )

    gain_500 = r500["qwc"]["total_rmse_on"] / r500["gc"]["total_rmse_on"]
    gain_1000 = r1000["qwc"]["total_rmse_on"] / r1000["gc"]["total_rmse_on"]
    ax5.text(
        x_rand[1],
        max(rand_tot_off[1], rand_tot_on[1]) + 0.30,
        f"开复用后\nGC 仍低 {gain_500:.2f}×",
        ha="center",
        va="bottom",
        fontsize=7.6,
        fontweight="bold",
        color=C_GC,
        linespacing=1.2,
    )
    ax5.text(
        x_rand[3],
        max(rand_tot_off[3], rand_tot_on[3]) + 0.30,
        f"开复用后\nGC 仍低 {gain_1000:.2f}×",
        ha="center",
        va="bottom",
        fontsize=7.6,
        fontweight="bold",
        color=C_GC,
        linespacing=1.2,
    )

    from matplotlib.patches import Patch

    legend_handles = [
        Patch(facecolor="#7A8B99", label="关闭复用（不相交划分）"),
        Patch(facecolor=C_QWC, label="QWC（(a) 复用倍率 / (b–e) 开启复用，0 CNOT）"),
        Patch(facecolor=C_GC, label="GC（(a) 复用倍率 / (b–e) 开启复用）"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=3,
        frameon=False,
        fontsize=8.4,
        bbox_to_anchor=(0.52, -0.01),
    )
    save_fig(fig, "fig3_shot_reuse")


def plot_all_figures() -> None:
    """绘制全部三张论文插图并输出到 figs/ 目录。"""
    plot_fig1_brickwall_circuit()
    plot_fig2_qwc_vs_gc()
    plot_fig3_shot_reuse()


if __name__ == "__main__":
    plot_all_figures()
