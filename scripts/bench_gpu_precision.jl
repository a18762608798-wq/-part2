#!/usr/bin/env julia
"""GPU FP32 vs FP64 精度与耗时基准（QuKitAer + QuKitAddons 版本，写入 data/bench_gpu_precision.json）。"""

using CUDA
using JSON3
using Printf
using Random
using Statistics
using QuKitCore
using QuKitAer
using QuKitAddons

const PART2_ROOT = abspath(joinpath(@__DIR__, ".."))
include(joinpath(PART2_ROOT, "src", "Part2.jl"))
using .Part2.Models
using .Part2.ShadowExp

function main()
    CUDA.functional() || error("CUDA GPU not available")
    dev = CUDA.device()
    gpu_name = CUDA.name(dev)
    vram_gib = round(CUDA.totalmem(dev) / 1024^3; digits=2)
    @printf("GPU: %s | VRAM: %.2f GiB | CUDA.jl %s\n", gpu_name, vram_gib, string(pkgversion(CUDA)))

    # 1. MPS 条件采样内核：CPU FP64 vs GPU FP64 vs GPU FP32（10..50 比特，B=20,000, shots=1）
    println("\n=== 1. MPS 批量条件采样精度与耗时（B=20,000, shots=1）===")
    mps_rows = Any[]
    for n in (10, 20, 30, 40, 50)
        bsz = 20_000
        c = build_polarized_state(n)
        mps = mps_from_circuit(c; precision=Float64, cutoff=1e-12)
        rng = Xoshiro(42 + n)
        th64 = rand(rng, Float64, bsz, n) .* pi
        ph64 = rand(rng, Float64, bsz, n) .* (2pi)
        th32 = Float32.(th64)
        ph32 = Float32.(ph64)

        b_cpu64 = AerBackend(method=:matrix_product_state, device=:cpu, precision=Float64)
        b_gpu64 = AerBackend(method=:matrix_product_state, device=:gpu, precision=Float64)
        b_gpu32 = AerBackend(method=:matrix_product_state, device=:gpu, precision=Float32)

        # warmup
        sample_rotated(b_cpu64, mps, th64[1:256, :], ph64[1:256, :]; shots=1, rng=Xoshiro(1))
        sample_rotated(b_gpu64, mps, th64, ph64; shots=1, rng=Xoshiro(1)); CUDA.synchronize()
        sample_rotated(b_gpu32, mps, th32, ph32; shots=1, rng=Xoshiro(1)); CUDA.synchronize()

        t0 = time()
        sample_rotated(b_cpu64, mps, th64, ph64; shots=1, rng=Xoshiro(2))
        t_cpu64 = time() - t0

        CUDA.synchronize(); t0 = time()
        for _ in 1:3
            sample_rotated(b_gpu64, mps, th64, ph64; shots=1, rng=Xoshiro(2))
            CUDA.synchronize()
        end
        t_gpu64 = (time() - t0) / 3

        CUDA.synchronize(); t0 = time()
        for _ in 1:3
            sample_rotated(b_gpu32, mps, th32, ph32; shots=1, rng=Xoshiro(2))
            CUDA.synchronize()
        end
        t_gpu32 = (time() - t0) / 3

        row = Dict{String,Any}(
            "n" => n,
            "chi" => max_bond_dim(mps),
            "batch_size" => bsz,
            "t_cpu64_ms" => round(t_cpu64 * 1e3; digits=2),
            "t_gpu64_ms" => round(t_gpu64 * 1e3; digits=2),
            "t_gpu32_ms" => round(t_gpu32 * 1e3; digits=2),
            "speedup_gpu64_vs_cpu" => round(t_cpu64 / t_gpu64; digits=2),
            "speedup_gpu32_vs_cpu" => round(t_cpu64 / t_gpu32; digits=2),
            "speedup_fp32_vs_fp64" => round(t_gpu64 / t_gpu32; digits=2),
        )
        push!(mps_rows, row)
        @printf("  n=%2d (chi=%2d, B=%d): CPU64=%7.2f ms | GPU64=%6.2f ms (%.1fx) | GPU32=%6.2f ms (%.1fx, FP32/FP64=%.2fx)\n",
                n, row["chi"], bsz, row["t_cpu64_ms"], row["t_gpu64_ms"], row["speedup_gpu64_vs_cpu"],
                row["t_gpu32_ms"], row["speedup_gpu32_vs_cpu"], row["speedup_fp32_vs_fp64"])
    end

    # 2. 10 比特端到端 Classical Shadow (N_U=200,000, N_M=1, L=1,600, T=30 trials): GPU FP64 vs FP32
    println("\n=== 2. 10 比特端到端 Classical Shadow 多轮统计 RMSE 对比 (T=30, N_U=200,000) ===")
    n = 10
    num_settings = 200_000
    num_trials = 30
    qc = build_polarized_state(n)
    sv = evolve(AerBackend(method=:statevector, device=:cpu, precision=Float64), qc)
    mps = mps_from_circuit(qc; precision=Float64, cutoff=1e-14)
    scenarios = [
        ("random_500", sample_random_pauli_hamiltonian(n, 500; seed=2026)),
        ("random_1000", sample_random_pauli_hamiltonian(n, 1000; seed=2027)),
        ("local_12body", sample_random_1_2_body(n, 100; seed=2026)),
    ]
    all_labels = String[]
    slices = Dict{String,Any}()
    offset = 0
    for (name, h) in scenarios
        ex = [expectation(sv, p) for p in h.terms]
        slices[name] = (offset + 1, offset + length(h), ex, sum(ex))
        for p in h.terms
            push!(all_labels, String(p))
        end
        offset += length(h)
    end
    h_all = pauli_sum_from_labels(all_labels)

    stat_report = Dict{String,Any}()
    for ens in (:pauli, :haar)
        ens_str = String(ens)
        stat_report[ens_str] = Dict{String,Any}()
        for (mode_name, prec) in (("gpu_fp64", Float64), ("gpu_fp32", Float32))
            b = AerBackend(method=:matrix_product_state, device=:gpu, precision=prec)
            # warmup
            run_random_shadow_trial_mps(b, mps, h_all, ens; bases=1000, shots=1, rng=Xoshiro(1), precision=prec, device=:gpu, batch_size=1000)
            CUDA.synchronize()

            t0 = time()
            trials_mat = Matrix{Float64}(undef, num_trials, length(h_all))
            for t in 1:num_trials
                trials_mat[t, :] = run_random_shadow_trial_mps(
                    b, mps, h_all, ens;
                    bases=num_settings, shots=1, rng=Xoshiro(2026 + t * 1000),
                    precision=prec, device=:gpu, batch_size=20_000,
                )
            end
            CUDA.synchronize()
            dt = time() - t0
            sc_stats = Dict{String,Any}()
            for (name, _) in scenarios
                s_i, e_i, ex, ex_tot = slices[name]
                sub = trials_mat[:, s_i:e_i]
                st = summarize_trials(sub, ex, ex_tot)
                sc_stats[name] = Dict{String,Any}(
                    "mean_term_rmse" => round(st["mean_term_rmse"]; digits=6),
                    "total_rmse" => round(st["total_rmse"]; digits=4),
                )
            end
            stat_report[ens_str][mode_name] = Dict{String,Any}(
                "total_sec_30trials" => round(dt; digits=3),
                "sec_per_trial" => round(dt / num_trials; digits=4),
                "scenarios" => sc_stats,
            )
            @printf("  [%-5s %-8s] 30 trials = %5.2fs (%.4fs/tr) | local=%.5f/%.4f | rand1000=%.4f/%.2f\n",
                    ens_str, mode_name, dt, dt / num_trials,
                    sc_stats["local_12body"]["mean_term_rmse"], sc_stats["local_12body"]["total_rmse"],
                    sc_stats["random_1000"]["mean_term_rmse"], sc_stats["random_1000"]["total_rmse"])
        end
    end

    out = Dict{String,Any}(
        "gpu_name" => gpu_name,
        "state" => "polarized",
        "vram_gib" => vram_gib,
        "cuda_jl_version" => string(pkgversion(CUDA)),
        "mps_sample_kernel" => mps_rows,
        "multi_trial_rmse" => stat_report,
    )
    out_path = joinpath(PART2_ROOT, "data", "bench_gpu_precision.json")
    open(out_path, "w") do io
        JSON3.pretty(io, out)
        println(io)
    end
    @printf("\n已写入 %s\n", out_path)
end

main()
