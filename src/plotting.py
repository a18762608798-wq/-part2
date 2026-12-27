"""使用 matplotlib 绘制论文全部矢量图（输出 PDF 与 PNG 预览到 figs/ 目录）。"""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess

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
SHADOW_DATA_PATH = REPO_ROOT / "data" / "exp_shadow_results.json"
MPS_SCALING_PATH = REPO_ROOT / "data" / "exp_qwc_mps_scaling.json"
FIG_DIR = REPO_ROOT / "figs"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# 统一配色方案
C_QWC = "#2B5B84"     # 深海蓝：QWC（跨组复用，0 CNOT）
C_GC = "#1B7F5C"      # 松石绿：GC（跨组复用）
C_DERAND = "#D97706"  # 琥珀橙：去随机化 Pauli（0 CNOT）
C_PAULI = "#7C5295"   # 紫罗兰：随机正交 Pauli（0 CNOT）
C_HAAR = "#C44E52"    # 砖红：随机单比特 Haar（0 CNOT）
C_GRAY = "#666666"


def save_fig(fig: plt.Figure, stem: str) -> None:
    pdf_path = FIG_DIR / f"{stem}.pdf"
    png_path = FIG_DIR / f"{stem}.png"
    fig.savefig(pdf_path, bbox_inches="tight", dpi=300)
    # 部分 Matplotlib 版本会将 Noto CJK 的 CFF 字体标为 TrueType。
    # 用 Cairo 重新嵌入字形，保留矢量线条和可检索的图中文字。
    converter = shutil.which("pdftocairo")
    if converter:
        result = subprocess.run(
            [converter, "-pdf", "-", "-"], input=pdf_path.read_bytes(),
            capture_output=True, check=True,
        )
        if not result.stdout.startswith(b"%PDF-"):
            raise ValueError(f"未生成有效的 PDF 图件 {stem}")
        pdf_path.write_bytes(result.stdout)
    fig.savefig(png_path, bbox_inches="tight", dpi=200)
    plt.close(fig)
    print(f"Saved: {pdf_path.name} / {png_path.name}")


def plot_fig1_brickwall_circuit() -> None:
    """图 1：10 比特一维砖墙纠缠初态制备线路示意图。"""
    n_qubits = 10
    fig, ax = plt.subplots(figsize=(10.2, 4.4))

    y_pos = np.arange(n_qubits)[::-1] * 0.62
    x_start = 0.0
    x_ry1 = 1.15
    x_cx_even = 2.65
    x_cx_odd = 3.85
    x_rz = 5.25
    x_ry2 = 6.75
    x_basis = 8.45
    x_meas = 9.85
    x_end = 10.45

    for k in range(n_qubits):
        y = y_pos[k]
        ax.plot([x_start, x_end], [y, y], color="#333333", lw=1.0, zorder=1)
        ax.text(
            x_start - 0.16,
            y,
            rf"$q_{k}\;(|0\rangle)$",
            ha="right",
            va="center",
            fontsize=8.8,
        )

    def draw_gate(
        cx: float,
        cy: float,
        label: str,
        w: float = 0.96,
        h: float = 0.36,
        fc: str = "#EEF4FA",
        ec: str = C_QWC,
        fs: float = 7.8,
    ) -> None:
        box = FancyBboxPatch(
            (cx - w / 2, cy - h / 2),
            w,
            h,
            boxstyle="round,pad=0.03,rounding_size=0.06",
            facecolor=fc,
            edgecolor=ec,
            linewidth=1.0,
            zorder=3,
        )
        ax.add_patch(box)
        ax.text(cx, cy, label, ha="center", va="center", fontsize=fs, zorder=4)

    def draw_cnot(cx: float, ctrl_k: int, tgt_k: int) -> None:
        yc, yt = y_pos[ctrl_k], y_pos[tgt_k]
        ax.plot([cx, cx], [yc, yt], color="#1D3557", lw=1.25, zorder=2)
        ax.add_patch(Circle((cx, yc), 0.065, color="#1D3557", zorder=4))
        ax.add_patch(
            Circle((cx, yt), 0.135, facecolor="white", edgecolor="#1D3557", lw=1.2, zorder=3)
        )
        ax.plot([cx - 0.095, cx + 0.095], [yt, yt], color="#1D3557", lw=1.1, zorder=4)
        ax.plot([cx, cx], [yt - 0.095, yt + 0.095], color="#1D3557", lw=1.1, zorder=4)

    for k in range(n_qubits):
        draw_gate(x_ry1, y_pos[k], rf"$R_y(\theta_{k})$")
    for k in range(0, n_qubits - 1, 2):
        draw_cnot(x_cx_even, k, k + 1)
    for k in range(1, n_qubits - 1, 2):
        draw_cnot(x_cx_odd, k, k + 1)
    for k in range(n_qubits):
        draw_gate(x_rz, y_pos[k], rf"$R_z(\phi_{k})$", fc="#F2F7F4", ec=C_GC)
        draw_gate(x_ry2, y_pos[k], rf"$R_y(\psi_{k})$", fc="#EEF4FA", ec=C_QWC)

    y_bot, y_top = y_pos[-1] - 0.24, y_pos[0] + 0.24
    basis_box = FancyBboxPatch(
        (x_basis - 0.62, y_bot),
        1.24,
        y_top - y_bot,
        boxstyle="round,pad=0.04,rounding_size=0.10",
        facecolor="#FFF7EA",
        edgecolor="#C87A19",
        linewidth=1.2,
        linestyle="--",
        zorder=3,
    )
    ax.add_patch(basis_box)
    ax.text(
        x_basis,
        (y_bot + y_top) / 2,
        "换基电路 $V$\n\nQWC / 去随机 /\n随机 Pauli / Haar:\n单比特旋转\n\nGC:\nClifford 线路",
        ha="center",
        va="center",
        fontsize=6.9,
        color="#7A4608",
        zorder=4,
    )

    for k in range(n_qubits):
        y = y_pos[k]
        draw_gate(x_meas, y, "", w=0.42, h=0.34, fc="#F5F5F5", ec="#444444")
        t_arc = np.linspace(0.18 * np.pi, 0.82 * np.pi, 40)
        ax.plot(
            x_meas + 0.12 * np.cos(t_arc),
            y - 0.06 + 0.12 * np.sin(t_arc),
            color="#333333",
            lw=0.9,
            zorder=4,
        )
        ax.annotate(
            "",
            xy=(x_meas + 0.11, y + 0.09),
            xytext=(x_meas - 0.02, y - 0.06),
            arrowprops={"arrowstyle": "->", "lw": 0.9, "color": "#333333"},
            zorder=4,
        )

    ax.axvline(x=7.55, color="#888888", lw=0.9, ls=":", zorder=1)
    y_label = y_top + 0.24
    ax.text(x_ry1, y_label, "层 1: $R_y$", ha="center", va="bottom", fontsize=8.4, color=C_QWC)
    ax.text(
        (x_cx_even + x_cx_odd) / 2,
        y_label,
        "层 2–3: 砖墙 CNOT\n(偶键 + 奇键)",
        ha="center",
        va="bottom",
        fontsize=8.2,
        color="#1D3557",
    )
    ax.text(
        (x_rz + x_ry2) / 2,
        y_label,
        "层 4–5: 非 Clifford 旋转",
        ha="center",
        va="bottom",
        fontsize=8.4,
        color=C_GC,
    )
    ax.text(x_basis, y_label, "测量换基", ha="center", va="bottom", fontsize=8.4, color="#7A4608")
    ax.text(x_meas, y_label, "$Z$ 读出", ha="center", va="bottom", fontsize=8.4, color="#333333")

    ax.set_xlim(-1.15, x_end + 0.1)
    ax.set_ylim(y_bot - 0.12, y_top + 0.62)
    ax.axis("off")
    save_fig(fig, "fig1_brickwall_circuit")


def _get_nu_entry(entries: list[dict], nu: int) -> dict:
    for e in entries:
        if e["num_settings"] == nu:
            return e
    raise KeyError(nu)


def plot_fig2_highweight_comparison() -> None:
    """图 2：全空间随机高权重哈密顿量（L=500, 1000）下四方案等预算（2e5 shots, T=200）对比。"""
    unified = {d["name"]: d for d in json.loads(DATA_PATH.read_text(encoding="utf-8"))}
    shadow = {
        d["name"]: d
        for d in json.loads(SHADOW_DATA_PATH.read_text(encoding="utf-8"))["scenarios"]
    }

    names = ["random_500", "random_1000"]
    xlabels = ["全空间随机\n($L=500,\\;\\bar{w}=7.56$)", "全空间随机\n($L=1000,\\;\\bar{w}=7.52$)"]

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.85))
    fig.subplots_adjust(wspace=0.38)

    x = np.arange(2)

    # ── (a) 互异测量电路数（对确定性三方案对比；随机方案注明抽基次数） ──
    ax0 = axes[0]
    w0 = 0.23
    offs0 = np.array([-w0, 0.0, w0])
    g_gc = [unified[n]["gc"]["num_groups"] for n in names]
    g_qwc = [unified[n]["qwc"]["num_groups"] for n in names]
    g_dr = [shadow[n]["derandomized"][0]["num_unique_bases"] for n in names]

    for off, vals, col, lbl in [
        (offs0[0], g_gc, C_GC, "GC（跨组复用）"),
        (offs0[1], g_qwc, C_QWC, "QWC（跨组复用，0 CNOT）"),
        (offs0[2], g_dr, C_DERAND, "去随机化 Pauli（0 CNOT）"),
    ]:
        bars = ax0.bar(x + off, vals, width=w0 * 0.9, color=col, edgecolor="#222222", lw=0.55, label=lbl, zorder=3)
        for bar, val in zip(bars, vals):
            ax0.text(
                bar.get_x() + bar.get_width() / 2,
                val + 16,
                f"{val}",
                ha="center",
                va="bottom",
                fontsize=7.6,
                fontweight="bold",
                color="#222222",
            )
    for i in range(2):
        ax0.text(
            x[i] + offs0[0],
            g_gc[i] + 95,
            "$-79.0\\%$",
            ha="center",
            va="bottom",
            fontsize=7.6,
            fontweight="bold",
            color=C_GC,
        )
    ax0.text(
        0.5,
        0.92,
        "随机 Pauli / Haar 各抽基 $2\\times 10^5$ 次",
        transform=ax0.transAxes,
        ha="center",
        va="top",
        fontsize=7.2,
        color=C_HAAR,
        bbox={"boxstyle": "round,pad=0.24", "fc": "#FFF5F5", "ec": "#E5B4B6", "lw": 0.7},
    )
    ax0.set_xticks(x)
    ax0.set_xticklabels(xlabels, fontsize=8.3)
    ax0.set_ylim(0, 1060)
    ax0.set_ylabel("互异测量电路数（组）", fontsize=8.8)
    ax0.set_title("(a) 确定性方案的测量电路数", fontsize=9.3, fontweight="bold", pad=8)
    ax0.grid(axis="y", ls="--", alpha=0.32, zorder=0)
    ax0.spines["top"].set_visible(False)
    ax0.spines["right"].set_visible(False)

    # ── (b) 逐项平均 RMSE & (c) 总期望 RMSE（对数纵轴，五方案并列） ──
    methods = [
        ("GC（跨组复用）", C_GC),
        ("QWC（跨组复用，0 CNOT）", C_QWC),
        ("去随机化 Pauli（0 CNOT）", C_DERAND),
        ("随机 Pauli（$200\\mathrm{k}\\times 1$）", C_PAULI),
        ("随机 Haar（$200\\mathrm{k}\\times 1$）", C_HAAR),
    ]
    term_mat = np.zeros((2, 5), dtype=float)
    tot_mat = np.zeros((2, 5), dtype=float)
    for i, n in enumerate(names):
        u = unified[n]
        s = shadow[n]
        dr = s["derandomized"][0]
        pl = _get_nu_entry(s["random_pauli"], 200_000)
        hr = _get_nu_entry(s["random_haar"], 200_000)
        term_mat[i] = [
            u["gc"]["mean_term_rmse_on"],
            u["qwc"]["mean_term_rmse_on"],
            dr["mean_term_rmse"],
            pl["mean_term_rmse"],
            hr["mean_term_rmse"],
        ]
        tot_mat[i] = [
            u["gc"]["total_rmse_on"],
            u["qwc"]["total_rmse_on"],
            dr["total_rmse"],
            pl["total_rmse"],
            hr["total_rmse"],
        ]

    w1 = 0.155
    offs1 = (np.arange(5) - 2.0) * w1

    for ax, mat, ylabel, title, fmt, ylim in [
        (
            axes[1],
            term_mat,
            r"逐项平均 $\overline{\mathrm{RMSE}}_P$（对数）",
            "(b) 逐项平均 RMSE 对比",
            "{:.3f}",
            (0.01, 0.42),
        ),
        (
            axes[2],
            tot_mat,
            r"总期望 $\widehat{\langle H\rangle}$ RMSE（对数）",
            "(c) 总期望估计 RMSE 对比",
            "{:.2f}",
            (0.22, 16.0),
        ),
    ]:
        for m_i, (m_lbl, m_col) in enumerate(methods):
            bars = ax.bar(
                x + offs1[m_i],
                mat[:, m_i],
                width=w1 * 0.90,
                color=m_col,
                edgecolor="#222222",
                lw=0.55,
                label=m_lbl,
                zorder=3,
            )
            for b_i, (bar, val) in enumerate(zip(bars, mat[:, m_i])):
                dx = 0.0
                ymul = 1.09
                if ax is axes[1]:
                    if m_i == 1:
                        dx = -0.035
                    elif m_i == 2:
                        dx = -0.01
                        ymul = 1.24
                    elif m_i == 3:
                        dx = -0.028
                    elif m_i == 4:
                        dx = 0.028
                elif ax is axes[2]:
                    if m_i == 1:
                        dx = -0.028
                    elif m_i == 2:
                        dx = 0.018
                        ymul = 1.16
                    elif m_i == 3:
                        dx = -0.022
                    elif m_i == 4:
                        dx = 0.022
                ax.text(
                    bar.get_x() + bar.get_width() / 2 + dx,
                    val * ymul,
                    fmt.format(val),
                    ha="center",
                    va="bottom",
                    fontsize=5.9 if ax is axes[1] else 6.6,
                    fontweight="bold",
                    color="#222222",
                    zorder=6,
                )
        ax.set_yscale("log")
        ax.set_ylim(*ylim)
        ax.set_xticks(x)
        ax.set_xticklabels(xlabels, fontsize=8.3)
        ax.set_ylabel(ylabel, fontsize=8.8)
        ax.set_title(title, fontsize=9.3, fontweight="bold", pad=8)
        ax.grid(axis="y", which="both", ls="--", alpha=0.28, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=5,
        frameon=False,
        fontsize=7.8,
        bbox_to_anchor=(0.51, -0.09),
    )
    save_fig(fig, "fig2_highweight_comparison")


def plot_fig3_local_comparison() -> None:
    """图 3：随机 1+2-body 局域低权重哈密顿量（L=100）下五方案等预算（2e5 shots, T=200）对比。"""
    u_loc = {d["name"]: d for d in json.loads(DATA_PATH.read_text(encoding="utf-8"))}["local_12body"]
    s_loc = {
        d["name"]: d
        for d in json.loads(SHADOW_DATA_PATH.read_text(encoding="utf-8"))["scenarios"]
    }["local_12body"]

    dr = s_loc["derandomized"][0]  # M=100, uniq=91
    pl_200k = _get_nu_entry(s_loc["random_pauli"], 200_000)
    hr_200k = _get_nu_entry(s_loc["random_haar"], 200_000)

    fig, axes = plt.subplots(1, 3, figsize=(12.4, 4.0))
    fig.subplots_adjust(wspace=0.35)

    bar_labels = [
        f"QWC+复用\n({u_loc['qwc']['num_groups']}基)",
        f"GC+复用\n({u_loc['gc']['num_groups']}基)",
        f"去随机化\n({dr['num_unique_bases']}基)",
        "随机Pauli\n(200k×1)",
        "随机Haar\n(200k×1)",
    ]
    bar_colors = [C_QWC, C_GC, C_DERAND, C_PAULI, C_HAAR]
    term_vals = [
        u_loc["qwc"]["mean_term_rmse_on"],
        u_loc["gc"]["mean_term_rmse_on"],
        dr["mean_term_rmse"],
        pl_200k["mean_term_rmse"],
        hr_200k["mean_term_rmse"],
    ]
    tot_vals = [
        u_loc["qwc"]["total_rmse_on"],
        u_loc["gc"]["total_rmse_on"],
        dr["total_rmse"],
        pl_200k["total_rmse"],
        hr_200k["total_rmse"],
    ]

    x_b = np.arange(5)
    for ax, vals, ylabel, title, fmt, ymax in [
        (
            axes[0],
            term_vals,
            r"逐项平均 $\overline{\mathrm{RMSE}}_P$",
            "(a) 逐项平均 RMSE 对比",
            "{:.4f}",
            0.0080,
        ),
        (
            axes[1],
            tot_vals,
            r"总期望 $\widehat{\langle H\rangle}$ RMSE",
            "(b) 总期望估计 RMSE 对比",
            "{:.4f}",
            0.082,
        ),
    ]:
        bars = ax.bar(x_b, vals, width=0.58, color=bar_colors, edgecolor="#222222", lw=0.6, zorder=3)
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + ymax * 0.024,
                fmt.format(val),
                ha="center",
                va="bottom",
                fontsize=7.1,
                fontweight="bold",
                color="#222222",
            )
        ax.set_xticks(x_b)
        ax.set_xticklabels(bar_labels, fontsize=7.2)
        ax.set_ylim(0, ymax)
        ax.set_ylabel(ylabel, fontsize=8.8)
        ax.set_title(title, fontsize=9.3, fontweight="bold", pad=8)
        ax.grid(axis="y", ls="--", alpha=0.32, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # ── (c) 随机 Pauli & 随机 Haar 随抽基次数 N_U 的总期望 RMSE 折中曲线 ──
    ax2 = axes[2]
    nus = np.array([e["num_settings"] for e in s_loc["random_haar"]], dtype=float)
    p_tot = np.array([e["total_rmse"] for e in s_loc["random_pauli"]], dtype=float)
    h_tot = np.array([e["total_rmse"] for e in s_loc["random_haar"]], dtype=float)

    q_nu = float(u_loc["qwc"]["num_groups"])
    g_nu = float(u_loc["gc"]["num_groups"])
    d_nu = float(dr["num_unique_bases"])
    q_tot = u_loc["qwc"]["total_rmse_on"]
    g_tot = u_loc["gc"]["total_rmse_on"]
    d_tot = dr["total_rmse"]

    ax2.plot(
        nus,
        p_tot,
        marker="o",
        lw=1.9,
        markersize=5.8,
        color=C_PAULI,
        label="随机 Pauli（$N_U \\times N_M = 2\\times 10^5$）",
        zorder=4,
    )
    ax2.plot(
        nus,
        h_tot,
        marker="s",
        lw=1.9,
        ls="--",
        markersize=5.6,
        color=C_HAAR,
        label="随机 Haar（$N_U \\times N_M = 2\\times 10^5$）",
        zorder=4,
    )
    ax2.axhline(q_tot, color=C_QWC, ls=":", lw=1.2, alpha=0.8)
    ax2.scatter(
        [q_nu], [q_tot], marker="^", s=85, color=C_QWC, edgecolor="#111111", lw=0.7, zorder=6,
        label=f"QWC+复用（{int(q_nu)} 电路，0 CNOT）",
    )
    ax2.scatter(
        [g_nu], [g_tot], marker="v", s=85, color=C_GC, edgecolor="#111111", lw=0.7, zorder=6,
        label=f"GC+复用（{int(g_nu)} 电路）",
    )
    ax2.axhline(d_tot, color=C_DERAND, ls="-.", lw=1.2, alpha=0.85)
    ax2.scatter(
        [d_nu], [d_tot], marker="*", s=140, color=C_DERAND, edgecolor="#111111", lw=0.6, zorder=7,
        label=f"去随机化 Pauli（{int(d_nu)} 电路，0 CNOT）",
    )

    ax2.annotate(
        f"{p_tot[0]:.3f}",
        xy=(nus[0], p_tot[0]),
        xytext=(6, 4),
        textcoords="offset points",
        fontsize=7.3,
        fontweight="bold",
        color=C_PAULI,
    )
    ax2.annotate(
        f"{p_tot[-1]:.4f}",
        xy=(nus[-1], p_tot[-1]),
        xytext=(-4, 11),
        textcoords="offset points",
        ha="right",
        fontsize=7.3,
        fontweight="bold",
        color=C_PAULI,
    )
    ax2.annotate(
        f"{h_tot[-1]:.4f}",
        xy=(nus[-1], h_tot[-1]),
        xytext=(-6, -22),
        textcoords="offset points",
        ha="right",
        fontsize=7.3,
        fontweight="bold",
        color=C_HAAR,
        bbox={"boxstyle": "round,pad=0.12", "fc": "white", "ec": "none", "alpha": 0.85},
        zorder=8,
    )
    ax2.annotate(
        f"{q_tot:.4f}",
        xy=(q_nu, q_tot),
        xytext=(6, -13),
        textcoords="offset points",
        fontsize=7.3,
        fontweight="bold",
        color=C_QWC,
    )
    ax2.annotate(
        f"{d_tot:.4f}",
        xy=(d_nu, d_tot),
        xytext=(7, -14),
        textcoords="offset points",
        fontsize=7.3,
        fontweight="bold",
        color="#B45309",
    )

    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlim(5.5, 380_000)
    ax2.set_ylim(0.042, 0.68)
    ax2.set_xlabel("测量基数（随机方案按抽基次数计）", fontsize=8.5)
    ax2.set_ylabel("总期望估计 RMSE（对数）", fontsize=8.8)
    ax2.set_title("(c) 测量基数与总期望误差", fontsize=9.3, fontweight="bold", pad=8)
    ax2.grid(True, which="both", ls="--", alpha=0.28)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    handles, labels = ax2.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=3,
        frameon=False,
        fontsize=7.8,
        bbox_to_anchor=(0.51, -0.14),
    )
    save_fig(fig, "fig3_local_comparison")


def plot_fig4_mps_scaling() -> None:
    """图 4：10–50 比特局域低权重（固定 23% 1+2-body 占比）GPU-MPS 尺度扩展对比。"""
    raw = json.loads(MPS_SCALING_PATH.read_text(encoding="utf-8"))
    rows = raw["scaling"]

    ns = np.array([r["num_qubits"] for r in rows])
    qwc = [r["qwc"] for r in rows]
    labels = [f"{n}\n({r['num_terms']})" for n, r in zip(ns, rows)]
    fig, (counts, terms, totals) = plt.subplots(1, 3, figsize=(12.8, 3.95))
    fig.subplots_adjust(wspace=0.46)
    for ax in (counts, terms, totals):
        ax.set_xticks(ns)
        ax.set_xticklabels(labels, fontsize=8.5)
        ax.set_xlim(ns[0] - 4.5, ns[-1] + 4.5)
        ax.tick_params(axis="y", labelsize=8.5)
        ax.grid(axis="y", ls="--", alpha=0.3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    counts.set_title("(a) QWC 电路数与复用倍率", fontsize=10, fontweight="bold", pad=10)
    groups = [q["num_groups"] for q in qwc]
    counts.bar(ns, groups, width=5.6, color=C_QWC, zorder=3)
    counts.set_ylim(0, 34)
    counts.set_ylabel("测量电路数", color=C_QWC, fontsize=9)
    counts.tick_params(axis="y", labelcolor=C_QWC)
    for x, count in zip(ns, groups):
        counts.text(x, count / 2, str(count), ha="center", va="center",
                    fontsize=9, fontweight="bold", color="white", zorder=4)

    reuse = counts.twinx()
    factors = [q["mean_reuse_factor"] for q in qwc]
    reuse.plot(ns, factors, marker="D", lw=1.8, markersize=5, color=C_GC)
    reuse.set_ylim(0, 3.1)
    reuse.tick_params(axis="y", labelcolor=C_GC, labelsize=8.5)
    reuse.spines["top"].set_visible(False)
    for x, factor in zip(ns, factors):
        reuse.annotate(f"{factor:.2f}×", xy=(x, factor), xytext=(0, 7),
                       textcoords="offset points", ha="center", va="bottom",
                       fontsize=8, fontweight="bold", color=C_GC)

    series = [
        ("qwc", "QWC 复用与补轴", C_QWC, "^", "-"),
        ("derandomized_m100", "去随机化 Pauli", C_DERAND, "*", "-"),
        ("random_pauli_200kx1", "随机 Pauli", C_PAULI, "o", "--"),
        ("random_haar_200kx1", "随机 Haar", C_HAAR, "s", ":"),
    ]
    for ax, key, scale in ((terms, "mean_term_rmse", 1000), (totals, "total_rmse", 1)):
        for method, label, color, marker, style in series:
            values = [scale * r[method][key] for r in rows]
            ax.plot(ns, values, label=label, marker=marker, color=color, ls=style,
                    lw=1.8, markersize=8 if marker == "*" else 5.5,
                    zorder=5 if style == "-" else 4)
    terms.set_title(r"(b) 逐项平均 RMSE（$\times 10^{-3}$）", fontsize=10, fontweight="bold", pad=10)
    terms.set_xlabel("量子比特数 $n$（哈密顿量项数 $L$）", fontsize=9, labelpad=6)
    terms.set_ylim(5.0, 7.1)
    bound = 1000 * np.sqrt(9 / raw["meta"]["total_budget"])
    terms.axhline(bound, color=C_GRAY, ls="-.", lw=1)
    terms.text(ns[0] - 2, bound + 0.08, r"两体项参考线 $3/\sqrt{N_{\mathrm{tot}}}$",
               fontsize=8, color=C_GRAY, va="bottom")
    totals.set_title("(c) 总期望 RMSE", fontsize=10, fontweight="bold", pad=10)
    totals.set_ylim(0, 1.1 * max(r[m]["total_rmse"] for r in rows for m, *_ in series))
    handles, names = terms.get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=4, frameon=False,
               fontsize=9, bbox_to_anchor=(0.51, -0.14))
    save_fig(fig, "fig4_mps_scaling")


def plot_all_figures() -> None:
    """绘制全部四张论文正文插图并输出到 figs/ 目录。"""
    plot_fig1_brickwall_circuit()
    plot_fig2_highweight_comparison()
    plot_fig3_local_comparison()
    if MPS_SCALING_PATH.exists():
        plot_fig4_mps_scaling()
