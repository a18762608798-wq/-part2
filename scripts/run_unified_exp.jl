#!/usr/bin/env julia
"""运行 10 比特统一口径数值实验，并将结果写入 data/exp_unified_results.json。"""

using JSON3
using Printf

const PART2_ROOT = abspath(joinpath(@__DIR__, ".."))
include(joinpath(PART2_ROOT, "src", "Part2.jl"))
using .Part2.UnifiedExp

function main()
    t0 = time()
    results = run_unified_benchmark(
        num_qubits=10,
        total_budget=200_000,
        num_trials=200,
        seed=2026,
    )
    dt = time() - t0

    out_path = joinpath(PART2_ROOT, "data", "exp_unified_results.json")
    mkpath(dirname(out_path))
    open(out_path, "w") do io
        JSON3.pretty(io, results)
        println(io)
    end
    @printf("Saved: %s (elapsed %.2fs)\n", out_path, dt)

    for r in results
        q, g = r["qwc"], r["gc"]
        @printf("\n=== %s | <H>=%.6f | mean_w=%.2f | >1e-3: %d/%d (max=%.4f) ===\n",
                r["label"], r["exact_total"], r["mean_pauli_weight"],
                r["nontrivial_terms_gt_1e3"], r["num_terms"], r["max_abs_term_ev"])
        @printf("  压缩: QWC %d -> GC %d (%.2fx, -%.1f%%)\n",
                q["num_groups"], g["num_groups"],
                r["basis_compression_ratio"], r["basis_reduction_pct"])
        for (mode_name, m) in (("QWC", q), ("GC ", g))
            @printf("  %s: groups=%3d (size=%.2f/%d/s=%d) | CNOT=%.2f/%d | shots/g=%d | reuse=%.2fx(max %.0fx,%.1f%%) | termRMSE %.4f->%.4f(%.2fx) | totRMSE %.4f->%.4f(%.2fx) | nl_err=%.2e/%.2e\n",
                    mode_name, m["num_groups"], m["mean_group_size"], m["max_group_size"], m["singleton_groups"],
                    m["mean_cnot_per_group"], m["max_cnot_per_group"], m["shots_per_group"],
                    m["mean_reuse_factor"], m["max_reuse_factor"], m["reused_term_fraction"] * 100,
                    m["mean_term_rmse_off"], m["mean_term_rmse_on"], m["term_rmse_gain"],
                    m["total_rmse_off"], m["total_rmse_on"], m["total_rmse_gain"],
                    m["noiseless_abs_err_off"], m["noiseless_abs_err_on"])
        end
    end
end

main()
