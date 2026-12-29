#!/usr/bin/env julia
"""表 4。联合 QWC 与去随机化的基数相同，四种方案的每轮预算相同，写入 data/exp_joint_qwc.json。"""

using CUDA
using JSON3
using Printf
using Random
using Test
using QuKitCore
using QuKitAer
using QuKitAddons

const PART2_ROOT = abspath(joinpath(@__DIR__, ".."))
include(joinpath(PART2_ROOT, "src", "Part2.jl"))
using .Part2.Models
using .Part2.MPSScalingExp

function _to_plain_dict(obj)
    if obj isa AbstractDict
        return Dict{String,Any}(String(k) => _to_plain_dict(v) for (k, v) in pairs(obj))
    elseif obj isa AbstractVector
        return [_to_plain_dict(x) for x in obj]
    elseif obj isa NamedTuple
        return Dict{String,Any}(String(k) => _to_plain_dict(v) for (k, v) in pairs(obj))
    else
        return obj
    end
end

function main()
    t_start = time()
    source_path = joinpath(PART2_ROOT, "data", "exp_qwc_mps_scaling.json")
    isfile(source_path) || error("Missing baseline file $source_path; run run_qwc_mps_scaling.jl first.")
    baseline = JSON3.read(read(source_path, String))
    meta = baseline["meta"]
    seed = Int(meta["seed"])
    budget = Int(meta["total_budget"])
    trials = Int(meta["num_trials"])
    dr_steps = Int(meta["derandomized_steps"])
    eta = Float64(meta["derandomized_eta"])
    budget_tag = Dict(21 => "21", 200 => "200", 20_000 => "20k", 200_000 => "200k")[budget]
    random_keys = ("random_pauli_$(budget_tag)x1", "random_haar_$(budget_tag)x1")

    use_gpu = CUDA.functional()
    device = use_gpu ? :gpu : :cpu
    mps_backend = AerBackend(method=:matrix_product_state, device=device, precision=Float32)

    records = Any[]
    for row in baseline["scaling"]
        n = Int(row["num_qubits"])
        size_l = Int(row["num_terms"])
        h = sample_random_1_2_body(n, size_l; seed=seed)
        mps = mps_from_circuit(build_polarized_state(n); precision=Float64, cutoff=1e-12)
        mu = mps_pauli_expectations(mps, h)
        @test isapprox(sum(mu), Float64(row["exact_total"]); atol=1e-11, rtol=0)

        ref = _to_plain_dict(row["derandomized_m$(dr_steps)"])
        dr_bases, dr_weights = derandomize_pauli(h, dr_steps; eta=eta)
        ds = allocate_shots(dr_weights, budget)
        @test ds == [Int(x) for x in ref["shots_per_basis"]]
        @test length(dr_bases) == Int(ref["num_unique_bases"])

        raw_bases = qwc_bases(h, group_qwc(h))
        initial = fill_idle_bases(h, raw_bases)
        t0 = time()
        bases, shots, info = optimize_joint_qwc(h, initial, length(dr_bases), budget; rng=Xoshiro(seed))
        opt_time = time() - t0
        @test length(bases) == length(dr_bases)

        moments = product_moments(mps, h)
        derand = merge(ref, evaluate_design(h, dr_bases, ds, mu, moments, budget))
        joint = evaluate_design(h, bases, shots, mu, moments, budget)
        @test isapprox(joint["objective"], info.objective; atol=1e-11, rtol=0)

        t0 = time()
        sample_seed = seed + 300 * n
        evs, stats = mps_run_basis_reuse_trials(
            mps_backend, mps, h, bases, shots;
            num_trials=trials, seed=sample_seed,
        )
        use_gpu && CUDA.synchronize()
        sim_time = time() - t0
        st = summarize_jackknife(evs, mu, sum(mu))
        merge!(joint, stats, st, Dict{String,Any}(
            "sim_time_sec" => sim_time,
            "opt_time_sec" => opt_time,
            "sample_seed" => sample_seed,
            "optimizer" => _to_plain_dict(info),
        ))

        theory = random_shadow_theory(h, mu, moments, budget)
        rec = Dict{String,Any}(
            "num_qubits" => n,
            "num_terms" => size_l,
            "exact_total" => sum(mu),
            "derandomized_m$(dr_steps)" => derand,
            "joint_qwc" => joint,
        )
        for key in random_keys
            rec[key] = merge(_to_plain_dict(row[key]), theory)
        end
        push!(records, rec)

        for (name, design) in (("DR", derand), ("joint", joint))
            @printf("n=%2d %-5s bases=%3d J=%.6f term=%.6f (th=%.6f) tot=%.6f (th=%.6f)\n",
                    n, name, length(dr_bases), design["objective"],
                    design["mean_term_rmse"], design["theory_mean_term_rmse"],
                    design["total_rmse"], design["theory_total_rmse"])
        end
    end

    out_meta = _to_plain_dict(meta)
    out_meta["baseline_file"] = basename(source_path)
    out_meta["total_elapsed_sec"] = time() - t_start
    out_path = joinpath(PART2_ROOT, "data", "exp_joint_qwc.json")
    open(out_path, "w") do io
        JSON3.pretty(io, Dict("meta" => out_meta, "scaling" => records))
        println(io)
    end
    @printf("\n已写入 %s（总耗时 %.2fs）\n", out_path, time() - t_start)
end

main()
