module UnifiedExp

using LinearAlgebra
using Random
using Statistics
using QuKitCore
using QuKitAer
using QuKitAddons

using ..Models: build_polarized_state,
                sample_random_pauli_hamiltonian,
                sample_random_1_2_body

export run_scenario, run_unified_benchmark, sample_multinomial!

"""
    sample_multinomial!(counts::Vector{Int}, rng::AbstractRNG, n::Int, probs::Vector{Float64})

使用精确二项逐项抽样（对短向量高效且精确）从 Multinomial(n, probs) 抽样。
当 n 较小时自动切换为累积概率二分查找抽样。
"""
function sample_multinomial!(
    counts::Vector{Int},
    rng::AbstractRNG,
    n::Int,
    probs::Vector{Float64},
    cdf::Vector{Float64},
)
    fill!(counts, 0)
    n <= 0 && return counts
    m = length(probs)
    # 预计算 cdf 下的二分抽样，n=2000, m=1024 时只需 ~2000*10 次比较，极快且精确
    @inbounds for _ in 1:n
        u = rand(rng)
        lo = 1
        hi = m
        while lo < hi
            mid = (lo + hi) >>> 1
            if cdf[mid] < u
                lo = mid + 1
            else
                hi = mid
            end
        end
        counts[lo] += 1
    end
    return counts
end

@inline function _build_cdf(probs::Vector{Float64})
    cdf = cumsum(probs)
    cdf[end] = 1.0
    return cdf
end

function _count_gates(c::Circuit)
    cnots = 0
    oneqs = 0
    for op in c.ops
        if op.gate isa CX
            cnots += 1
        elseif !(op.gate isa Measure)
            oneqs += 1
        end
    end
    return cnots, oneqs
end

function _noiseless_expectation_from_probs(
    h::PauliSum,
    plan,
    probs_list::Vector{Vector{Float64}};
    reuse_shots::Bool,
)
    n = h.nqubits
    dim = 1 << n
    sums = zeros(Float64, length(h))
    eff = zeros(Float64, length(h))
    for (j, hits) in enumerate(plan.hits)
        pvec = probs_list[j]
        w_j = Float64(plan.shots[j])
        for (i, sgn, mask) in hits
            (!reuse_shots && plan.assigned[i] != j) && continue
            ev = 0.0
            @inbounds for idx in 0:(dim - 1)
                parity = isodd(count_ones(UInt64(idx) & mask)) ? -1.0 : 1.0
                ev += pvec[idx + 1] * parity
            end
            sums[i] += w_j * sgn * ev
            eff[i] += w_j
        end
    end
    terms = sums ./ eff
    return sum(terms .* h.coeffs), terms, eff
end

function run_scenario(
    name::String,
    label::String,
    h::PauliSum,
    qc::Circuit;
    total_budget::Int=200_000,
    num_trials::Int=200,
    seed::Int=2026,
)
    sv_backend = AerBackend(method=:statevector, device=:cpu, precision=Float64)
    sv = evolve(sv_backend, qc)
    exact_term_evs = [expectation(sv, p) for p in h.terms]
    exact_total = sum(exact_term_evs .* h.coeffs)
    ws = [weight(p) for p in h.terms]
    nontrivial_count = count(x -> abs(x) > 1e-3, exact_term_evs)
    max_abs_term_ev = maximum(abs, exact_term_evs)

    num_qubits = qc.nqubits
    dim = 1 << num_qubits

    out = Dict{String,Any}(
        "name" => name,
        "label" => label,
        "num_qubits" => num_qubits,
        "num_terms" => length(h),
        "mean_pauli_weight" => mean(ws),
        "exact_total" => exact_total,
        "nontrivial_terms_gt_1e3" => nontrivial_count,
        "max_abs_term_ev" => max_abs_term_ev,
        "total_budget_target" => total_budget,
        "num_trials" => num_trials,
    )

    for mode in (:qwc, :gc)
        mode_str = String(mode)
        if mode === :qwc
            groups = group_qwc(h)
            raw_bases = qwc_bases(h, groups)
            idle_qubits_total = sum(num_qubits - weight(b) for b in raw_bases)
            hits_before_idle = sum(
                count(p -> qwc_commutes(p, b), h.terms) for b in raw_bases
            )
            bases = fill_idle_bases(h, raw_bases)
            hits_after_idle = sum(
                count(p -> qwc_commutes(p, b), h.terms) for b in bases
            )
            num_groups = length(groups)
            shots_per_group = max(1, total_budget ÷ num_groups)
            plan = product_plan(h, bases, fill(shots_per_group, num_groups); groups=groups)
            cnot_counts = zeros(Int, num_groups)
            oneq_counts = [count(q -> b[q] in ('X', 'Y'), 1:num_qubits) for b in bases]
        else
            groups = group_gc(h)
            raw_diags = [diagonalize_gc(h.terms[g]) for g in groups]
            raw_cs = [d.circuit for d in raw_diags]
            idle_qubits_total = sum(num_qubits - length(d.generators) for d in raw_diags)
            hits_before_idle = sum(
                count(p -> !isnothing(readout(c, p)), h.terms) for c in raw_cs
            )
            cs = [deepcopy(c) for c in raw_cs]
            QuKitAddons._fill_gc!(h, groups, cs)
            hits_after_idle = sum(
                count(p -> !isnothing(readout(c, p)), h.terms) for c in cs
            )
            num_groups = length(groups)
            shots_per_group = max(1, total_budget ÷ num_groups)
            plan = QuKitAddons._plan(h, cs, fill(shots_per_group, num_groups), nothing, groups)
            cnot_counts = Int[]
            oneq_counts = Int[]
            for c in cs
                cn, oq = _count_gates(c)
                push!(cnot_counts, cn)
                push!(oneq_counts, oq)
            end
        end

        group_sizes = [length(g) for g in groups]
        actual_total_shots = shots_per_group * num_groups

        # 预先精确计算每组测量线路的 Born 概率分布
        probs_list = Vector{Vector{Float64}}(undef, num_groups)
        cdfs_list = Vector{Vector{Float64}}(undef, num_groups)
        for j in 1:num_groups
            c_tot = Circuit(num_qubits)
            append!(c_tot.ops, qc.ops)
            append!(c_tot.ops, plan.rotations[j].ops)
            psi = evolve(sv_backend, c_tot)
            pvec = abs2.(psi)
            pvec ./= sum(pvec)
            probs_list[j] = pvec
            cdfs_list[j] = _build_cdf(pvec)
        end

        # 无采样精确校验（关 / 开复用）
        nl_off_val, _, _ = _noiseless_expectation_from_probs(h, plan, probs_list; reuse_shots=false)
        nl_on_val, _, eff_on = _noiseless_expectation_from_probs(h, plan, probs_list; reuse_shots=true)
        abs_err_nl_off = abs(nl_off_val - exact_total)
        abs_err_nl_on = abs(nl_on_val - exact_total)

        reuse_counts = eff_on ./ shots_per_group
        reuse_by_weight = Dict{String,Any}()
        for w in sort(unique(ws))
            idxs = findall(==(w), ws)
            vals = reuse_counts[idxs]
            reuse_by_weight[string(w)] = Dict{String,Any}(
                "count" => length(idxs),
                "mean_reuse" => mean(vals),
                "max_reuse" => maximum(vals),
            )
        end

        # num_trials 轮等预算共享多项分布采样（同时评估关 / 开跨组复用）
        eff_off_int = effective_shots(plan; reuse_shots=false)
        eff_on_int = effective_shots(plan; reuse_shots=true)

        total_errs_off = zeros(Float64, num_trials)
        total_errs_on = zeros(Float64, num_trials)
        term_sq_errs_off = zeros(Float64, length(h))
        term_sq_errs_on = zeros(Float64, length(h))

        # 多线程并行跑各轮（独立确定性 RNG 种子，完全可复现）
        seed_offset = mode === :qwc ? 4000 : 5000
        thread_sq_off = [zeros(Float64, length(h)) for _ in 1:Threads.maxthreadid()]
        thread_sq_on = [zeros(Float64, length(h)) for _ in 1:Threads.maxthreadid()]

        Threads.@threads for t in 1:num_trials
            tid = Threads.threadid()
            rng = Xoshiro(seed + seed_offset + t)
            counts_buf = Vector{Int}(undef, dim)
            sums_off = zeros(Float64, length(h))
            sums_on = zeros(Float64, length(h))
            for j in 1:num_groups
                sample_multinomial!(counts_buf, rng, shots_per_group, probs_list[j], cdfs_list[j])
                nz = findall(>(0), counts_buf)
                for (i, sgn, mask) in plan.hits[j]
                    acc = 0
                    @inbounds for idx1 in nz
                        cnt = counts_buf[idx1]
                        parity = isodd(count_ones(UInt64(idx1 - 1) & mask)) ? -1 : 1
                        acc += cnt * parity
                    end
                    val = Float64(sgn * acc)
                    sums_on[i] += val
                    if plan.assigned[i] == j
                        sums_off[i] += val
                    end
                end
            end
            tot_off = 0.0
            tot_on = 0.0
            sq_off = thread_sq_off[tid]
            sq_on = thread_sq_on[tid]
            @inbounds for i in eachindex(exact_term_evs)
                ev_o = sums_off[i] / eff_off_int[i]
                ev_n = sums_on[i] / eff_on_int[i]
                tot_off += h.coeffs[i] * ev_o
                tot_on += h.coeffs[i] * ev_n
                sq_off[i] += (ev_o - exact_term_evs[i])^2
                sq_on[i] += (ev_n - exact_term_evs[i])^2
            end
            total_errs_off[t] = tot_off - exact_total
            total_errs_on[t] = tot_on - exact_total
        end

        for tid in eachindex(thread_sq_off)
            term_sq_errs_off .+= thread_sq_off[tid]
            term_sq_errs_on .+= thread_sq_on[tid]
        end

        term_rmse_off = sqrt.(term_sq_errs_off ./ num_trials)
        term_rmse_on = sqrt.(term_sq_errs_on ./ num_trials)
        total_rmse_off = sqrt(mean(abs2, total_errs_off))
        total_rmse_on = sqrt(mean(abs2, total_errs_on))

        out[mode_str] = Dict{String,Any}(
            "num_groups" => num_groups,
            "mean_group_size" => mean(group_sizes),
            "max_group_size" => maximum(group_sizes),
            "singleton_groups" => count(==(1), group_sizes),
            "mean_cnot_per_group" => mean(cnot_counts),
            "max_cnot_per_group" => maximum(cnot_counts),
            "total_cnot" => sum(cnot_counts),
            "mean_1q_per_group" => mean(oneq_counts),
            "max_1q_per_group" => maximum(oneq_counts),
            "shots_per_group" => shots_per_group,
            "actual_total_shots" => actual_total_shots,
            "noiseless_abs_err_off" => abs_err_nl_off,
            "noiseless_abs_err_on" => abs_err_nl_on,
            "fill_idle_basis" => true,
            "idle_qubits_total" => idle_qubits_total,
            "compat_hits_before_idle_fill" => hits_before_idle,
            "compat_hits_after_idle_fill" => hits_after_idle,
            "mean_reuse_factor" => mean(reuse_counts),
            "median_reuse_factor" => median(reuse_counts),
            "max_reuse_factor" => maximum(reuse_counts),
            "reused_term_fraction" => mean(reuse_counts .> 1.0),
            "reuse_by_weight" => reuse_by_weight,
            "mean_term_rmse_off" => mean(term_rmse_off),
            "mean_term_rmse_on" => mean(term_rmse_on),
            "term_rmse_gain" => mean(term_rmse_off) / mean(term_rmse_on),
            "total_rmse_off" => total_rmse_off,
            "total_rmse_on" => total_rmse_on,
            "total_rmse_gain" => total_rmse_off / total_rmse_on,
        )
    end

    q_g = out["qwc"]["num_groups"]
    g_g = out["gc"]["num_groups"]
    out["basis_compression_ratio"] = q_g / g_g
    out["basis_reduction_pct"] = (1.0 - g_g / q_g) * 100.0
    out["rmse_ratio_qwc_over_gc_off"] = out["qwc"]["total_rmse_off"] / out["gc"]["total_rmse_off"]
    return out
end

function run_unified_benchmark(;
    num_qubits::Int=10,
    total_budget::Int=200_000,
    num_trials::Int=200,
    seed::Int=2026,
    axes=nothing,
    scenarios_override=nothing,
)
    qc = build_polarized_state(num_qubits; axes=axes)
    scenarios = if scenarios_override !== nothing
        scenarios_override
    else
        [
            ("random_500", "全空间随机 (L=500)", sample_random_pauli_hamiltonian(num_qubits, 500; seed=seed)),
            ("random_1000", "全空间随机 (L=1000)", sample_random_pauli_hamiltonian(num_qubits, 1000; seed=seed)),
            ("local_12body", "随机 1+2-body (L=100)", sample_random_1_2_body(num_qubits, 100; seed=seed)),
        ]
    end

    results = Vector{Dict{String,Any}}()
    for (name, label, h) in scenarios
        res = run_scenario(name, label, h, qc; total_budget=total_budget, num_trials=num_trials, seed=seed)
        res["state"] = "polarized"
        push!(results, res)
    end
    return results
end

end # module UnifiedExp
