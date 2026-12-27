#!/usr/bin/env python3
"""运行 10 比特统一口径数值实验，并将结果写入 data/exp_unified_results.json。"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.experiment import run_unified_benchmark


async def main() -> None:
    results = await run_unified_benchmark(
        num_qubits=10,
        total_budget=200_000,
        num_trials=200,
        seed=2026,
    )

    out_path = REPO_ROOT / "data" / "exp_unified_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved: {out_path}")

    for r in results:
        q, g = r["qwc"], r["gc"]
        print(
            f"\n=== {r['label']} | <H>={r['exact_total']:.6f} | "
            f"mean_w={r['mean_pauli_weight']:.2f} | >1e-3: {r['nontrivial_terms_gt_1e3']}/{r['num_terms']} "
            f"(max={r['max_abs_term_ev']:.4f}) ==="
        )
        print(
            f"  压缩: QWC {q['num_groups']} -> GC {g['num_groups']} "
            f"({r['basis_compression_ratio']:.2f}x, -{r['basis_reduction_pct']:.1f}%)"
        )
        for mode_name, m in (("QWC", q), ("GC ", g)):
            print(
                f"  {mode_name}: groups={m['num_groups']:3d} "
                f"(size={m['mean_group_size']:.2f}/{m['max_group_size']}/s={m['singleton_groups']}) "
                f"| CNOT={m['mean_cnot_per_group']:.2f}/{m['max_cnot_per_group']} "
                f"| shots/g={m['shots_per_group']} "
                f"| reuse={m['mean_reuse_factor']:.2f}x(max {m['max_reuse_factor']:.0f}x,{m['reused_term_fraction']*100:.1f}%) "
                f"| termRMSE {m['mean_term_rmse_off']:.4f}->{m['mean_term_rmse_on']:.4f}({m['term_rmse_gain']:.2f}x) "
                f"| totRMSE {m['total_rmse_off']:.4f}->{m['total_rmse_on']:.4f}({m['total_rmse_gain']:.2f}x) "
                f"| nl_err={m['noiseless_abs_err_off']:.2e}/{m['noiseless_abs_err_on']:.2e}"
            )


if __name__ == "__main__":
    asyncio.run(main())
