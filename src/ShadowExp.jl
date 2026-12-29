module ShadowExp

using LinearAlgebra
using Random
using Statistics
using CUDA
using QuKitCore
using QuKitAer
using QuKitAddons

using ..UnifiedExp: sample_multinomial!, _build_cdf

export estimate_memory_comparison,
       verify_dense_equivalence,
       run_random_shadow_trial_mps,
       run_derandomized_trials_sv,
       summarize_trials

function estimate_memory_comparison(
    num_qubits::Int,
    num_settings::Int,
    num_terms::Int;
    batch_size::Int=2000,
)
    dim = 1 << num_qubits
    dense_one_bytes = dim * dim * 16 # ComplexF64
    dense_all_gb = (dense_one_bytes * num_settings) / 1024.0^3
    eff_b = min(num_settings, batch_size)
    # streaming peak: rotated probs/state (eff_b * dim * 16) + angles/words/postproc
    streaming_bytes = eff_b * (dim * 16 + num_qubits * 3 * 8 + 8) + num_terms * 64
    streaming_mb = streaming_bytes / 1024.0^2
    return Dict{String,Any}(
        "num_qubits" => num_qubits,
        "num_settings" => num_settings,
        "dense_one_setting_mb" => dense_one_bytes / 1024.0^2,
        "dense_all_settings_gb" => dense_all_gb,
        "streaming_peak_mb" => streaming_mb,
        "compression_factor" => (dense_one_bytes * num_settings) / streaming_bytes,
    )
end

function _pauli_matrix_2x2(c::Char)
    if c == 'I'
        return ComplexF64[1 0; 0 1]
    elseif c == 'X'
        return ComplexF64[0 1; 1 0]
    elseif c == 'Y'
        return ComplexF64[0 -im; im 0]
    elseif c == 'Z'
        return ComplexF64[1 0; 0 -1]
    else
        throw(ArgumentError("invalid Pauli char $c"))
    end
end

function _pauli_dense_matrix(p::PauliString)
    mat = _pauli_matrix_2x2(p[1])
    for q in 2:p.nqubits
        mat = kron(mat, _pauli_matrix_2x2(p[q]))
    end
    return mat
end

"""
    verify_dense_equivalence(qc::Circuit, h::PauliSum; num_settings::Int=8, seed::Int=42)

在 4 比特上验证显式构造完整 2^n × 2^n 经典影子密度矩阵与无矩阵流式 `shadow_estimate` 的严格等价性。
"""
function verify_dense_equivalence(qc::Circuit, h::PauliSum; num_settings::Int=8, seed::Int=42)
    n = qc.nqubits
    b = AerBackend(method=:matrix_product_state, device=:cpu, precision=Float64)
    p_mats = [_pauli_dense_matrix(p) for p in h.terms]
    res = Dict{String,Any}()
    for ens in (:pauli, :haar)
        rng = Xoshiro(seed + (ens === :pauli ? 0 : 1000))
        batch = sample_shadow(b, qc, ens; bases=num_settings, shots=1, rng=rng, precision=Float64)
        fact = shadow_estimate(batch, h; device=:cpu, details=true).terms
        # Dense reconstruction: rho_hat = mean_i kron_q (3/2 * (I + s_{i,q} (d_{i,q} · sigma)) - I)
        # = mean_i kron_q (I/2 + (3/2) s_{i,q} (d_{i,q} · sigma))
        I2 = ComplexF64[1 0; 0 1]
        X2 = ComplexF64[0 1; 1 0]
        Y2 = ComplexF64[0 -im; im 0]
        Z2 = ComplexF64[1 0; 0 -1]
        rho = zeros(ComplexF64, 1 << n, 1 << n)
        for i in 1:num_settings
            w = batch.words[i, 1]
            local_mats = Vector{Matrix{ComplexF64}}(undef, n)
            for q in 1:n
                bit = (w >> (n - q)) & UInt64(1)
                sgn = bit == 0 ? 1.0 : -1.0
                dx, dy, dz = batch.directions[i, 1, q], batch.directions[i, 2, q], batch.directions[i, 3, q]
                local_mats[q] = 0.5 .* I2 .+ (1.5 * sgn) .* (dx .* X2 .+ dy .* Y2 .+ dz .* Z2)
            end
            snap = local_mats[1]
            for q in 2:n
                snap = kron(snap, local_mats[q])
            end
            rho .+= snap
        end
        rho ./= num_settings
        dense = [real(tr(rho * M)) for M in p_mats]
        res[String(ens)] = Dict{String,Any}("max_abs_diff" => maximum(abs.(fact .- dense)))
    end
    return res
end

"""
    run_random_shadow_trial_mps(backend, mps, h, ensemble; bases, shots, rng, precision, device)

复用已制备的 `RightCanonicalMPS`，通过 `QuKitAer.sample_rotated` 与 `QuKitAddons.shadow_estimate`
执行单轮无矩阵流式 Classical Shadow 估计（支持分块降低显存峰值）。
"""
function run_random_shadow_trial_mps(
    backend::AerBackend,
    mps::RightCanonicalMPS,
    h::PauliSum,
    ensemble::Symbol;
    bases::Int,
    shots::Int=1,
    rng::AbstractRNG=Random.default_rng(),
    precision::Type{<:AbstractFloat}=Float32,
    device::Symbol=:gpu,
    batch_size::Int=20_000,
)
    n = h.nqubits
    chunk_b = min(bases, batch_size)
    acc = zeros(Float64, length(h))
    done = 0
    while done < bases
        cur = min(chunk_b, bases - done)
        th, ph, dirs = QuKitAddons._directions(rng, precision, n, cur, ensemble)
        words = sample_rotated(backend, mps, th, ph; shots=shots, rng=rng)
        batch = ShadowBatch(dirs, words)
        est = shadow_estimate(batch, h; device=device, details=true).terms
        acc .+= est .* cur
        done += cur
    end
    return acc ./ bases
end

"""
    run_derandomized_trials_sv(qc, h, bases, weights; total_budget, num_trials, seed)

在去随机化测量基上使用 10 比特精确态矢 Born 概率执行 `num_trials` 轮等预算多项分布采样。
"""
function run_derandomized_trials_sv(
    qc::Circuit,
    h::PauliSum,
    bases::Vector{<:PauliString},
    weights::AbstractVector{<:Real};
    total_budget::Int,
    num_trials::Int,
    seed::Int,
)
    n = qc.nqubits
    dim = 1 << n
    shots_per_group = allocate_shots(weights, total_budget)
    plan = product_plan(h, bases, shots_per_group)
    num_groups = length(bases)

    sv_backend = AerBackend(method=:statevector, device=:cpu, precision=Float64)
    probs_list = Vector{Vector{Float64}}(undef, num_groups)
    cdfs_list = Vector{Vector{Float64}}(undef, num_groups)
    for j in 1:num_groups
        c_tot = Circuit(n)
        append!(c_tot.ops, qc.ops)
        append!(c_tot.ops, plan.rotations[j].ops)
        psi = evolve(sv_backend, c_tot)
        pvec = abs2.(psi)
        pvec ./= sum(pvec)
        probs_list[j] = pvec
        cdfs_list[j] = _build_cdf(pvec)
    end

    eff_shots = effective_shots(plan; reuse_shots=true)
    cover_groups = zeros(Int, length(h))
    for hits in plan.hits, (i, _, _) in hits
        cover_groups[i] += 1
    end

    # 无采样精确核验
    exact_check = zeros(Float64, length(h))
    for (j, hits) in enumerate(plan.hits)
        pvec = probs_list[j]
        w_j = Float64(shots_per_group[j])
        for (i, sgn, mask) in hits
            ev = 0.0
            @inbounds for idx in 0:(dim - 1)
                ev += pvec[idx + 1] * (isodd(count_ones(UInt64(idx) & mask)) ? -1.0 : 1.0)
            end
            exact_check[i] += w_j * sgn * ev
        end
    end
    exact_check ./= eff_shots

    evs_trials = Matrix{Float64}(undef, num_trials, length(h))
    Threads.@threads for t in 1:num_trials
        rng = Xoshiro(seed + t)
        counts_buf = Vector{Int}(undef, dim)
        sums = zeros(Float64, length(h))
        for j in 1:num_groups
            sample_multinomial!(counts_buf, rng, shots_per_group[j], probs_list[j], cdfs_list[j])
            nz = findall(>(0), counts_buf)
            for (i, sgn, mask) in plan.hits[j]
                acc = 0
                @inbounds for idx1 in nz
                    cnt = counts_buf[idx1]
                    acc += cnt * (isodd(count_ones(UInt64(idx1 - 1) & mask)) ? -1 : 1)
                end
                sums[i] += Float64(sgn * acc)
            end
        end
        @inbounds for i in 1:length(h)
            evs_trials[t, i] = sums[i] / eff_shots[i]
        end
    end

    meta = Dict{String,Any}(
        "num_unique_bases" => num_groups,
        "actual_total_shots" => sum(shots_per_group),
        "covered_terms" => count(>(0), cover_groups),
        "uncovered_terms" => count(==(0), cover_groups),
        "mean_cover_groups" => mean(cover_groups),
        "mean_effective_shots" => mean(eff_shots),
        "min_effective_shots" => minimum(eff_shots),
        "exact_check" => exact_check,
    )
    return evs_trials, meta
end

function summarize_trials(
    evs_trials::Matrix{Float64},
    exact_terms::Vector{Float64},
    exact_total::Float64,
)
    num_trials, num_terms = size(evs_trials)
    term_rmse = Vector{Float64}(undef, num_terms)
    @inbounds for j in 1:num_terms
        s = 0.0
        ex = exact_terms[j]
        for t in 1:num_trials
            d = evs_trials[t, j] - ex
            s += d * d
        end
        term_rmse[j] = sqrt(s / num_trials)
    end
    total_ests = vec(sum(evs_trials; dims=2))
    total_rmse = sqrt(mean(x -> (x - exact_total)^2, total_ests))
    total_bias = mean(total_ests) - exact_total
    return Dict{String,Any}(
        "mean_term_rmse" => mean(term_rmse),
        "median_term_rmse" => median(term_rmse),
        "max_term_rmse" => maximum(term_rmse),
        "total_rmse" => total_rmse,
        "total_bias" => total_bias,
    )
end

end # module ShadowExp
