#!/usr/bin/env julia
"""运行 10 比特 Classical Shadow（随机 Pauli / 随机 Haar / 去随机化 Pauli）统一口径对比实验，
输出保存至 data/exp_shadow_results.json。"""

using CUDA
using JSON3
using Printf
using Random
using QuKitCore
using QuKitAer
using QuKitAddons

const PART2_ROOT = abspath(joinpath(@__DIR__, ".."))
include(joinpath(PART2_ROOT, "src", "Part2.jl"))
using .Part2.Models
using .Part2.ShadowExp

function main()
    t_start = time()
    num_qubits = 10
    total_budget = 200_000
    num_trials = 200
    base_seed = 2026
    use_gpu = CUDA.functional()
    device = use_gpu ? :gpu : :cpu
    precision = Float32
    batch_size = use_gpu ? 20_000 : 2_000

    # 1. 4 比特严格等价性校验
    qc4 = build_polarized_state(4)
    h4 = build_all_to_all_1_2_body(4)
    equiv_check = verify_dense_equivalence(qc4, h4; num_settings=8, seed=42)
    println("[等价校验 4q Dense vs Factorized] ", equiv_check)

    # 2. 构造与主文一致的 10 比特初态与三个哈密顿量
    qc = build_polarized_state(num_qubits)
    sv = evolve(AerBackend(method=:statevector, device=:cpu, precision=Float64), qc)
    mps = mps_from_circuit(qc; precision=Float64, cutoff=1e-14)

    scenarios = [
        ("random_500", "全空间随机 (L=500)", sample_random_pauli_hamiltonian(num_qubits, 500; seed=base_seed)),
        ("random_1000", "全空间随机 (L=1000)", sample_random_pauli_hamiltonian(num_qubits, 1000; seed=base_seed)),
        ("local_12body", "随机 1+2-body (L=100)", sample_random_1_2_body(num_qubits, 100; seed=base_seed)),
    ]

    # 合并全部待测 Pauli 串，一次随机 Shadow 采样同时评估全部 3 个实例
    all_label_set = Set{String}()
    for (_, _, h) in scenarios, p in h.terms
        push!(all_label_set, String(p))
    end
    all_labels = sort!(collect(all_label_set))
    h_all = pauli_sum_from_labels(all_labels)
    label_to_idx = Dict(lbl => i for (i, lbl) in enumerate(all_labels))
    all_exact = [expectation(sv, p) for p in h_all.terms]

    mem_benchmarks = [
        estimate_memory_comparison(num_qubits, nu, length(h_all); batch_size=2000)
        for nu in (200, 2_000, 20_000, 200_000)
    ]

    scenario_slices = Dict{String,Any}()
    for (name, label, h) in scenarios
        ids = [label_to_idx[String(p)] for p in h.terms]
        ex = all_exact[ids]
        scenario_slices[name] = (
            label = label,
            num_terms = length(h),
            ids = ids,
            exact_terms = ex,
            exact_total = sum(ex),
        )
    end

    # 3. 随机 Classical Shadow：pauli & haar，扫描 4 个 (N_U, N_M) 配比
    configs = [(200, 1000), (2_000, 100), (20_000, 10), (200_000, 1)]
    mps_backend = AerBackend(method=:matrix_product_state, device=device, precision=precision)
    @printf("[运行配置] backend=QuKitAer(%s), precision=%s, batch_size=%d, trials=%d, total_budget=%d\n",
            String(device), string(precision), batch_size, num_trials, total_budget)

    # 预热 GPU 内核
    for ens in (:pauli, :haar)
        _ = run_random_shadow_trial_mps(
            mps_backend, mps, h_all, ens;
            bases=100, shots=1, rng=Xoshiro(1), precision=precision, device=device, batch_size=100,
        )
    end
    use_gpu && CUDA.synchronize()

    random_results = Dict(name => Dict("pauli" => Any[], "haar" => Any[]) for (name, _, _) in scenarios)
    for ens in (:pauli, :haar)
        ens_str = String(ens)
        ens_offset = ens === :pauli ? 10_000 : 20_000
        for (cfg_idx, (num_u, num_m)) in enumerate(configs)
            t0 = time()
            evs_all = Matrix{Float64}(undef, num_trials, length(h_all))
            for t in 1:num_trials
                rng = Xoshiro(base_seed + ens_offset + (cfg_idx - 1) * 1000 + t)
                evs_all[t, :] = run_random_shadow_trial_mps(
                    mps_backend, mps, h_all, ens;
                    bases=num_u, shots=num_m, rng=rng,
                    precision=precision, device=device, batch_size=batch_size,
                )
            end
            use_gpu && CUDA.synchronize()
            dt = time() - t0
            @printf("[%5s N_U=%6d x N_M=%4d] %d trials done in %.2fs (QuKitAer/%s/%s)\n",
                    ens_str, num_u, num_m, num_trials, dt, String(device), string(precision))

            for (name, _, _) in scenarios
                sc = scenario_slices[name]
                sub_evs = evs_all[:, sc.ids]
                st = summarize_trials(sub_evs, sc.exact_terms, sc.exact_total)
                entry = Dict{String,Any}(
                    "num_settings" => num_u,
                    "shots_per_setting" => num_m,
                    "actual_total_shots" => num_u * num_m,
                    "runtime_sec_all_trials" => round(dt; digits=2),
                )
                merge!(entry, st)
                push!(random_results[name][ens_str], entry)
                @printf("    %-12s: term_rmse=%.5f, total_rmse=%.4f\n",
                        name, st["mean_term_rmse"], st["total_rmse"])
            end
        end
    end

    # 4. 去随机化 Pauli 测量
    derand_specs = Dict(
        "local_12body" => [
            (tag="steps100_eta0.9", steps=100, eta=0.9),
            (tag="steps200_eta0.9", steps=200, eta=0.9),
            (tag="steps500_eta0.9", steps=500, eta=0.9),
        ],
        "random_500" => [
            (tag="steps1000_eta4.0", steps=1000, eta=4.0),
        ],
        "random_1000" => [
            (tag="steps1000_eta8.0", steps=1000, eta=8.0),
        ],
    )

    derand_results = Dict(name => Any[] for (name, _, _) in scenarios)
    for (name, _, h) in scenarios
        sc = scenario_slices[name]
        for (spec_idx, spec) in enumerate(derand_specs[name])
            t0 = time()
            ub, bw = derandomize_pauli(h, spec.steps; eta=spec.eta)
            evs_tr, meta = run_derandomized_trials_sv(
                qc, h, ub, bw;
                total_budget=total_budget,
                num_trials=num_trials,
                seed=base_seed + 30_000 + (spec_idx - 1) * 100,
            )
            dt = time() - t0
            nl_err = maximum(abs.(meta["exact_check"] .- sc.exact_terms))
            st = summarize_trials(evs_tr, sc.exact_terms, sc.exact_total)
            entry = Dict{String,Any}(
                "tag" => spec.tag,
                "steps" => spec.steps,
                "eta" => spec.eta,
                "num_unique_bases" => meta["num_unique_bases"],
                "actual_total_shots" => meta["actual_total_shots"],
                "covered_terms" => meta["covered_terms"],
                "uncovered_terms" => meta["uncovered_terms"],
                "mean_cover_groups" => meta["mean_cover_groups"],
                "mean_effective_shots" => meta["mean_effective_shots"],
                "min_effective_shots" => meta["min_effective_shots"],
                "noiseless_max_term_err" => nl_err,
                "runtime_sec" => round(dt; digits=2),
            )
            merge!(entry, st)
            push!(derand_results[name], entry)
            @printf("[derand %-12s %s] uniq=%4d, cov=%d/%d, nl=%.2e, term_rmse=%.5f, total_rmse=%.4f (%.2fs)\n",
                    name, spec.tag, meta["num_unique_bases"], meta["covered_terms"], length(h),
                    nl_err, st["mean_term_rmse"], st["total_rmse"], dt)
        end
    end

    # 5. 保存统一 JSON 结果
    out_scenarios = Any[]
    for (name, label, _) in scenarios
        sc = scenario_slices[name]
        push!(out_scenarios, Dict{String,Any}(
            "name" => name,
            "label" => label,
            "num_terms" => sc.num_terms,
            "exact_total" => sc.exact_total,
            "random_pauli" => random_results[name]["pauli"],
            "random_haar" => random_results[name]["haar"],
            "derandomized" => derand_results[name],
        ))
    end

    out_data = Dict{String,Any}(
        "meta" => Dict{String,Any}(
            "num_qubits" => num_qubits,
            "total_budget_target" => total_budget,
            "state" => "polarized",
            "num_trials" => num_trials,
            "seed" => base_seed,
            "backend" => use_gpu ? "qukit_cuda_mps" : "qukit_cpu_mps",
            "precision" => "single",
            "batch_size" => batch_size,
            "total_elapsed_sec" => round(time() - t_start; digits=2),
            "dense_vs_factorized_4q_check" => equiv_check,
            "memory_comparison_10q" => mem_benchmarks,
        ),
        "scenarios" => out_scenarios,
    )

    out_path = joinpath(PART2_ROOT, "data", "exp_shadow_results.json")
    mkpath(dirname(out_path))
    open(out_path, "w") do io
        JSON3.pretty(io, out_data)
        println(io)
    end
    @printf("\n已写入 %s（总耗时 %.2fs）\n", out_path, time() - t_start)
end

main()
