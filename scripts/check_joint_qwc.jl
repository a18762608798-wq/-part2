#!/usr/bin/env julia
"""验证联合 QWC 优化器约束、Jackknife 统计及 n=10 全枚举精确方差（对标 scripts/check_joint_qwc.py）。"""

using JSON3
using LinearAlgebra
using Printf
using Random
using Statistics
using Test
using QuKitCore
using QuKitAer
using QuKitAddons

const PART2_ROOT = abspath(joinpath(@__DIR__, ".."))
include(joinpath(PART2_ROOT, "src", "Part2.jl"))
using .Part2.Models
using .Part2.MPSScalingExp

function check_edge_cases()
    # PauliSum 规范化合并重复项；单恒等项在 3 组各 1 发下总有效发数为 3，目标为 1/3
    h = PauliSum([PauliString("I")], [1.0])
    bases, shots, info = optimize_joint_qwc(h, [PauliString("X"), PauliString("X")], 3, 3; rng=Xoshiro(2026))
    @test sort([String(b) for b in bases]) == ["X", "Y", "Z"]
    @test shots == [1, 1, 1]
    @test isapprox(info.objective, 1 / 3; atol=1e-12)

    h1 = PauliSum([PauliString("X")], [1.0])
    @test_throws ArgumentError optimize_joint_qwc(h1, [PauliString("Y")], 1, 3; rng=Xoshiro(2026))
    @test_throws ArgumentError optimize_joint_qwc(h1, [PauliString("X")], 2, 1; rng=Xoshiro(2026))
end

function check_trial_statistics()
    truth = [0.25, -0.5, 0.0]
    x = [-1.0, 0.0, 0.5, 0.75, 0.25]
    samples = hcat(truth[1] .+ x, truth[2] .- 0.5 .* x, fill(truth[3], length(x)))
    st = summarize_jackknife(samples, truth, sum(truth))
    totals = vec(sum(samples; dims=2))
    n = length(totals)
    @test isapprox(st["total_mean_sem"], std(totals; corrected=true) / sqrt(n); atol=1e-12)
    @test isapprox(st["total_rmse"]^2, st["total_bias"]^2 + (n - 1) * st["total_mean_sem"]^2; atol=1e-12)

    loo_term = Float64[]
    loo_tot = Float64[]
    for k in 1:n
        sub = samples[setdiff(1:n, k), :] .- truth'
        push!(loo_term, mean(sqrt.(vec(mean(sub .^ 2; dims=1)))))
        push!(loo_tot, sqrt(mean(vec(sum(sub; dims=2)) .^ 2)))
    end
    @test isapprox(st["mean_term_rmse_se"], std(loo_term; corrected=false) * sqrt(n - 1); atol=1e-12)
    @test isapprox(st["total_rmse_se"], std(loo_tot; corrected=false) * sqrt(n - 1); atol=1e-12)

    st_const = summarize_jackknife(ones(5, 1), [0.0], 0.0)
    @test st_const["total_rmse"] == 1.0 && st_const["total_mean_sem"] == 0.0 && st_const["total_rmse_se"] == 0.0
end

function check_saved_variances(data_dir::String)
    path = joinpath(data_dir, "exp_joint_qwc.json")
    if !isfile(path)
        println("No saved table 4 at $path yet, skipping enumeration")
        return
    end
    raw = JSON3.read(read(path, String))
    row = raw["scaling"][1]
    n = Int(row["num_qubits"])
    @test n == 10
    dim = 1 << n
    c = build_polarized_state(n)
    sv_backend = AerBackend(method=:statevector, device=:cpu, precision=Float64)
    h = sample_random_1_2_body(n, Int(row["num_terms"]); seed=2026)

    # 预先计算全部 1024 个大端读出比特串对各项的符号矩阵 (num_terms × 1024)
    masks = [bitreverse(only(p.xmask) | only(p.zmask)) >>> (64 - n) for p in h.terms]
    signs = Matrix{Float64}(undef, length(h), dim)
    for idx in 0:(dim - 1), i in 1:length(h)
        signs[i, idx + 1] = isodd(count_ones(UInt64(idx) & masks[i])) ? -1.0 : 1.0
    end

    for method in ("joint_qwc", "derandomized_m100")
        design = row[method]
        bases = [PauliString(String(s)) for s in design["bases_q0_first"]]
        shots = [Int(s) for s in design["shots_per_basis"]]
        B = length(bases)
        matches = BitMatrix(undef, B, length(h))
        for j in 1:B, i in 1:length(h)
            matches[j, i] = qwc_commutes(h.terms[i], bases[j])
        end
        eff = vec(sum(matches .* shots; dims=1))

        total_mean = 0.0
        total_var = 0.0
        for j in 1:B
            c_rot = Circuit(n)
            append!(c_rot.ops, c.ops)
            for q in 1:n
                ax = bases[j][q]
                ax == 'Y' && add!(c_rot, Sdg(), q)
                (ax == 'X' || ax == 'Y') && add!(c_rot, H(), q)
            end
            pvec = abs2.(evolve(sv_backend, c_rot))
            pvec ./= sum(pvec)
            # outcomes[idx] = sum_{i matched by j} signs[i, idx] / eff[i]
            outcomes = zeros(Float64, dim)
            for i in 1:length(h)
                matches[j, i] || continue
                inv_e = 1.0 / eff[i]
                @inbounds for idx in 1:dim
                    outcomes[idx] += signs[i, idx] * inv_e
                end
            end
            mu_j = dot(pvec, outcomes)
            var_j = dot(pvec, outcomes .^ 2) - mu_j^2
            total_mean += shots[j] * mu_j
            total_var += shots[j] * var_j
        end
        @test isapprox(total_mean, Float64(row["exact_total"]); atol=1e-11, rtol=0)
        err = sqrt(max(0.0, total_var)) - Float64(design["theory_total_rmse"])
        @test abs(err) < 1e-11
        @printf("%s n=10 exact enumeration RMSE discrepancy %.3g\n", method, err)
    end
end

function check_optimizer_scaling()
    seed = 2026
    total_shots = 20_000
    for (n, num_bases) in ((10, 91), (20, 100), (30, 100), (40, 100), (50, 100))
        pool_size = 3 * n + 9 * n * (n - 1) ÷ 2
        num_terms = round(Int, pool_size * 100 / 435)
        h = sample_random_1_2_body(n, num_terms; seed=seed)
        raw_bases = qwc_bases(h, group_qwc(h))
        initial = fill_idle_bases(h, raw_bases)
        t0 = time()
        bases, shots, info = optimize_joint_qwc(h, initial, num_bases, total_shots; rng=Xoshiro(seed))
        dt = time() - t0
        @test length(bases) == num_bases
        @test length(unique(bases)) == num_bases
        @test sum(shots) == total_shots
        @test all(>(0), shots)
        @test info.objective <= info.initial_objective + 1e-12
        # 复现性校验
        bases2, shots2, info2 = optimize_joint_qwc(h, initial, num_bases, total_shots; rng=Xoshiro(seed))
        @test bases == bases2 && shots == shots2 && info.objective == info2.objective
        @printf("n=%2d L=%4d bases=%3d initJ=%.6f finalJ=%.6f iters=%2d (%.3fs)\n",
                n, num_terms, num_bases, info.initial_objective, info.objective, info.iterations, dt)
    end
end

check_trial_statistics()
check_edge_cases()
check_saved_variances(joinpath(PART2_ROOT, "data"))
check_optimizer_scaling()
println("check_joint_qwc.jl PASSED")
