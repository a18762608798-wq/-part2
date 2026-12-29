#!/usr/bin/env julia
"""运行 10 至 50 比特 GPU-MPS 扩展实验，写入 data/exp_qwc_mps_scaling.json。"""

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
using .Part2.MPSScalingExp

const PAPER_BUDGET = 20_000
const PAPER_TRIALS = 2_000

function _circuit_depth(c::Circuit)
    layers = zeros(Int, c.nqubits)
    for op in c.ops
        op.gate isa Measure && continue
        d = maximum(layers[q] for q in op.qubits) + 1
        for q in op.qubits
            layers[q] = d
        end
    end
    return maximum(layers; init=0)
end

function main()
    state_name = "polarized"
    total_budget = PAPER_BUDGET
    num_trials = PAPER_TRIALS
    for arg in ARGS
        if startswith(arg, "--state=")
            state_name = split(arg, "="; limit=2)[2]
        elseif startswith(arg, "--budget=")
            total_budget = parse(Int, split(arg, "="; limit=2)[2])
        elseif startswith(arg, "--trials=")
            num_trials = parse(Int, split(arg, "="; limit=2)[2])
        end
    end

    build_state = state_name == "polarized" ? build_polarized_state : build_brickwall_state
    budget_tag = Dict(21 => "21", 200 => "200", 20_000 => "20k", 200_000 => "200k")[total_budget]
    dr_steps, eta = total_budget == 21 ? (21, 4.0) : (100, 0.9)
    is_paper = (state_name == "polarized" && total_budget == PAPER_BUDGET && num_trials == PAPER_TRIALS)
    suffix = is_paper ? "" : "_$(state_name)_$(budget_tag)"
    out_path = joinpath(PART2_ROOT, "data", "exp_qwc_mps_scaling$(suffix).json")

    t_all = time()
    density = 100.0 / 435.0
    qubit_list = [10, 20, 30, 40, 50]
    base_seed = 2026
    use_gpu = CUDA.functional()
    device = use_gpu ? :gpu : :cpu
    mps_backend = AerBackend(method=:matrix_product_state, device=device, precision=Float32)

    # 预热 GPU 内核
    mps_w = mps_from_circuit(build_state(10); precision=Float64, cutoff=1e-12)
    h_w = sample_random_1_2_body(10, 20; seed=1)
    for ens in (:pauli, :haar)
        _ = run_random_shadow_trial_mps(
            mps_backend, mps_w, h_w, ens;
            bases=100, shots=1, rng=Xoshiro(1), precision=Float32, device=device, batch_size=100,
        )
    end
    use_gpu && CUDA.synchronize()

    results = Any[]
    for n in qubit_list
        pool_size = 3 * n + 9 * (n * (n - 1) ÷ 2)
        num_terms = round(Int, pool_size * density)
        @printf("\n================ n=%d (1+2-body pool=%d, L=%d, %.2f%%) ================\n",
                n, pool_size, num_terms, 100 * num_terms / pool_size)

        t0 = time()
        qc = build_state(n)
        mps = mps_from_circuit(qc; precision=Float64, cutoff=1e-12)
        h = sample_random_1_2_body(n, num_terms; seed=base_seed)
        exact_terms = mps_pauli_expectations(mps, h)
        exact_total = sum(exact_terms)
        t_setup = time() - t0
        @printf("  MPS (chi=%d) + exact <H>=%.6f (%.2fs)\n", max_bond_dim(mps), exact_total, t_setup)

        # 1. QWC (跨组复用 + 零 CNOT 空闲补轴)
        t0 = time()
        groups = group_qwc(h)
        raw_bases = qwc_bases(h, groups)
        idle_bits = sum(n - weight(b) for b in raw_bases)
        filled_bases = fill_idle_bases(h, raw_bases)
        t_grp = time() - t0
        q_shots = allocate_shots(ones(length(filled_bases)), total_budget)

        t0 = time()
        evs_qwc, meta_qwc = mps_run_basis_reuse_trials(
            mps_backend, mps, h, filled_bases, q_shots;
            num_trials=num_trials, seed=base_seed + 100 * n,
        )
        use_gpu && CUDA.synchronize()
        t_qwc_sim = time() - t0
        st_qwc = summarize_jackknife(evs_qwc, exact_terms, exact_total)
        @printf("  [QWC+复用+补轴] grp=%3d (idle=%3d, grp %.3fs, sim %.2fs) | reuse=%.2fx (%.1f%%) | term=%.5f, tot=%.4f\n",
                length(filled_bases), idle_bits, t_grp, t_qwc_sim,
                meta_qwc["mean_reuse_factor"], meta_qwc["reused_term_fraction"] * 100,
                st_qwc["mean_term_rmse"], st_qwc["total_rmse"])

        # 2. 去随机化 Pauli
        t0 = time()
        dr_bases, dr_weights = derandomize_pauli(h, dr_steps; eta=eta)
        t_dr_opt = time() - t0
        dr_shots = allocate_shots(dr_weights, total_budget)
        t0 = time()
        evs_dr, meta_dr = mps_run_basis_reuse_trials(
            mps_backend, mps, h, dr_bases, dr_shots;
            num_trials=num_trials, seed=base_seed + 200 * n,
        )
        use_gpu && CUDA.synchronize()
        t_dr_sim = time() - t0
        st_dr = summarize_jackknife(evs_dr, exact_terms, exact_total)
        @printf("  [去随机化 M=%d] uniq=%3d (opt %.3fs, sim %.2fs) | reuse=%.2fx | term=%.5f, tot=%.4f\n",
                dr_steps, length(dr_bases), t_dr_opt, t_dr_sim,
                meta_dr["mean_reuse_factor"], st_dr["mean_term_rmse"], st_dr["total_rmse"])

        # 3. 随机 Pauli & 随机 Haar，每次抽基测量一次
        shadow_out = Dict{String,Any}()
        for (ens, s_off) in ((:pauli, 10_000), (:haar, 20_000))
            ens_str = String(ens)
            seed_start = is_paper ? (base_seed + 100_000 * n + s_off) : (base_seed + s_off + n * 1000)
            t0 = time()
            evs_sh = Matrix{Float64}(undef, num_trials, num_terms)
            for t in 1:num_trials
                evs_sh[t, :] = run_random_shadow_trial_mps(
                    mps_backend, mps, h, ens;
                    bases=total_budget, shots=1, rng=Xoshiro(seed_start + t - 1),
                    precision=Float32, device=device, batch_size=20_000,
                )
            end
            use_gpu && CUDA.synchronize()
            dt = time() - t0
            st = summarize_jackknife(evs_sh, exact_terms, exact_total)
            entry = Dict{String,Any}("seed_start" => seed_start, "runtime_sec" => round(dt; digits=2))
            merge!(entry, st)
            shadow_out[ens_str] = entry
            @printf("  [随机 %-5s %sx1] %d tr in %5.2fs (%.4fs/tr) | term=%.5f, tot=%.4f\n",
                    ens_str, budget_tag, num_trials, dt, dt / num_trials,
                    st["mean_term_rmse"], st["total_rmse"])
        end

        qwc_dict = Dict{String,Any}(
            "num_groups" => length(filled_bases),
            "shots_per_basis" => q_shots,
            "idle_qubits_total" => idle_bits,
            "group_time_sec" => round(t_grp; digits=3),
            "sim_time_sec" => round(t_qwc_sim; digits=3),
        )
        merge!(qwc_dict, meta_qwc, st_qwc)

        dr_dict = Dict{String,Any}(
            "shots_per_basis" => dr_shots,
            "num_unique_bases" => length(dr_bases),
            "opt_time_sec" => round(t_dr_opt; digits=3),
            "sim_time_sec" => round(t_dr_sim; digits=3),
        )
        merge!(dr_dict, meta_dr, st_dr)

        push!(results, Dict{String,Any}(
            "num_qubits" => n,
            "pool_size" => pool_size,
            "num_terms" => num_terms,
            "density" => num_terms / pool_size,
            "mps_max_bond_dim" => max_bond_dim(mps),
            "exact_total" => exact_total,
            "median_abs_expectation" => median(abs.(exact_terms)),
            "mean_squared_expectation" => mean(abs2, exact_terms),
            "terms_abs_below_0_1" => count(x -> abs(x) < 0.1, exact_terms),
            "circuit_depth" => _circuit_depth(qc),
            "qwc" => qwc_dict,
            "derandomized_m$(dr_steps)" => dr_dict,
            "random_pauli_$(budget_tag)x1" => shadow_out["pauli"],
            "random_haar_$(budget_tag)x1" => shadow_out["haar"],
        ))
    end

    out_data = Dict{String,Any}(
        "meta" => Dict{String,Any}(
            "state" => state_name,
            "seed" => base_seed,
            "derandomized_eta" => eta,
            "derandomized_steps" => dr_steps,
            "random_shots_per_setting" => 1,
            "qubit_list" => qubit_list,
            "density" => density,
            "total_budget" => total_budget,
            "num_trials" => num_trials,
            "rmse_se_method" => "delete_one_trial_jackknife",
            "backend" => use_gpu ? "qukit_cuda_mps" : "qukit_cpu_mps",
            "precision" => "single",
            "total_elapsed_sec" => round(time() - t_all; digits=2),
        ),
        "scaling" => results,
    )

    mkpath(dirname(out_path))
    open(out_path, "w") do io
        JSON3.pretty(io, out_data)
        println(io)
    end
    @printf("\n全部大尺度 GPU-MPS 实验已写入 %s（总耗时 %.2fs）\n", out_path, time() - t_all)
end

main()
