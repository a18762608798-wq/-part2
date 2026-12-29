module MPSScalingExp

using LinearAlgebra
using Random
using Statistics
using CUDA
using QuKitCore
using QuKitAer
using QuKitAddons

export summarize_jackknife,
       mps_pauli_expectations,
       mps_run_basis_reuse_trials,
       product_moments,
       evaluate_design,
       random_shadow_theory

function _rmse_and_se(errors::AbstractMatrix{Float64})
    # errors: (num_trials, M)
    num_trials = size(errors, 1)
    sq = errors .^ 2
    tot = vec(sum(sq; dims=1))
    rmse = sqrt.(tot ./ num_trials)
    if num_trials < 2
        return rmse, 0.0
    end
    # Delete-one-trial jackknife on mean(rmse)
    loo_means = Vector{Float64}(undef, num_trials)
    inv_tm1 = 1.0 / (num_trials - 1)
    M = size(errors, 2)
    @inbounds for t in 1:num_trials
        acc = 0.0
        for j in 1:M
            acc += sqrt(max(0.0, (tot[j] - sq[t, j]) * inv_tm1))
        end
        loo_means[t] = acc / M
    end
    mu = mean(loo_means)
    se = sqrt((num_trials - 1) / num_trials * sum(x -> (x - mu)^2, loo_means))
    return rmse, se
end

function summarize_jackknife(
    evs_trials::Matrix{Float64},
    exact_terms::Vector{Float64},
    exact_total::Float64,
)
    num_trials = size(evs_trials, 1)
    term_errors = evs_trials .- exact_terms'
    term_rmse, mean_term_rmse_se = _rmse_and_se(term_errors)
    total_ests = vec(sum(evs_trials; dims=2))
    total_errors = reshape(total_ests .- exact_total, :, 1)
    total_rmse_v, total_rmse_se = _rmse_and_se(total_errors)
    total_mean_sem = num_trials > 1 ? std(total_ests; corrected=true) / sqrt(num_trials) : 0.0
    return Dict{String,Any}(
        "mean_term_rmse" => mean(term_rmse),
        "mean_term_rmse_se" => mean_term_rmse_se,
        "median_term_rmse" => median(term_rmse),
        "max_term_rmse" => maximum(term_rmse),
        "total_rmse" => total_rmse_v[1],
        "total_rmse_se" => total_rmse_se,
        "total_bias" => mean(total_ests) - exact_total,
        "total_mean_sem" => total_mean_sem,
    )
end

function mps_pauli_expectations(mps::RightCanonicalMPS, h::PauliSum)
    evs = Vector{Float64}(undef, length(h))
    Threads.@threads for i in eachindex(h.terms)
        evs[i] = expectation(mps, h.terms[i])
    end
    return evs
end

function _bases_to_angles(bases::Vector{<:PauliString}, ::Type{F}) where {F<:AbstractFloat}
    B = length(bases)
    n = bases[1].nqubits
    th = zeros(F, B, n)
    ph = zeros(F, B, n)
    @inbounds for j in 1:B, q in 1:n
        axis = bases[j][q]
        if axis == 'X'
            th[j, q] = F(pi / 2)
        elseif axis == 'Y'
            th[j, q] = F(pi / 2)
            ph[j, q] = F(pi / 2)
        end
    end
    return th, ph
end

"""
    mps_run_basis_reuse_trials(backend, mps, h, bases, shots_per_basis; num_trials, seed)

复用单个右正交 MPS，在 GPU/CPU 上分批执行 `num_trials` 轮跨组复用测量，返回 `(evs_trials, stats)`。
内部按单组总发数打包到 `sample_rotated`，极大减少内核启动与显存传输。
"""
function mps_run_basis_reuse_trials(
    backend::AerBackend{F},
    mps::RightCanonicalMPS,
    h::PauliSum,
    bases::Vector{<:PauliString},
    shots_per_basis::Vector{Int};
    num_trials::Int,
    seed::Int,
    trial_chunk::Int=200,
) where {F}
    plan = product_plan(h, bases, shots_per_basis)
    num_terms = length(h)
    num_bases = length(bases)
    eff_shots = effective_shots(plan; reuse_shots=true)
    base_shots = effective_shots(plan; reuse_shots=false)
    reuse_factors = eff_shots ./ base_shots

    # 按组打包相等发数的基，每批处理 trial_chunk 轮，显存占用恒定且完全吃满 GPU 批处理
    th_all, ph_all = _bases_to_angles(bases, F)
    unique_shots = unique(shots_per_basis)
    shot_groups = [(s, findall(==(s), shots_per_basis)) for s in unique_shots]

    evs_trials = zeros(Float64, num_trials, num_terms)
    rng = Xoshiro(seed)

    done = 0
    while done < num_trials
        cur_t = min(trial_chunk, num_trials - done)
        # sums_chunk: (cur_t, num_terms)
        sums_chunk = zeros(Float64, cur_t, num_terms)
        for (s, g_idxs) in shot_groups
            th_g = th_all[g_idxs, :]
            ph_g = ph_all[g_idxs, :]
            # words: length(g_idxs) × (cur_t * s)
            words = sample_rotated(backend, mps, th_g, ph_g; shots=cur_t * s, rng=rng)
            # 多线程归约每个基对应的命中项
            Threads.@threads for t_local in 1:cur_t
                col_start = (t_local - 1) * s + 1
                col_stop = t_local * s
                for (local_j, j) in enumerate(g_idxs)
                    hits = plan.hits[j]
                    isempty(hits) && continue
                    @inbounds for (i, sgn, mask) in hits
                        odds = 0
                        for col in col_start:col_stop
                            odds += isodd(count_ones(words[local_j, col] & mask))
                        end
                        sums_chunk[t_local, i] += Float64(sgn * (s - 2 * odds))
                    end
                end
            end
        end
        @inbounds for t_local in 1:cur_t, i in 1:num_terms
            evs_trials[done + t_local, i] = sums_chunk[t_local, i] / eff_shots[i]
        end
        done += cur_t
    end

    stats = Dict{String,Any}(
        "num_unique_bases" => num_bases,
        "actual_total_shots" => sum(shots_per_basis),
        "covered_terms" => count(>(0), eff_shots),
        "uncovered_terms" => count(==(0), eff_shots),
        "mean_effective_shots" => mean(eff_shots),
        "min_effective_shots" => minimum(eff_shots),
        "mean_reuse_factor" => mean(reuse_factors),
        "median_reuse_factor" => median(reuse_factors),
        "max_reuse_factor" => maximum(reuse_factors),
        "reused_term_fraction" => mean(reuse_factors .> 1.0),
    )
    return evs_trials, stats
end

const _PAULI_MATS_4 = (
    ComplexF64[1 0; 0 1],     # 0: I
    ComplexF64[0 1; 1 0],     # 1: X
    ComplexF64[0 -im; im 0],  # 2: Y
    ComplexF64[1 0; 0 -1],    # 3: Z
)

function _pauli_codes_matrix(h::PauliSum)
    m = length(h)
    n = h.nqubits
    codes = Matrix{UInt8}(undef, m, n)
    @inbounds for i in 1:m
        p = h.terms[i]
        for q in 1:n
            c = p[q]
            codes[i, q] = c == 'I' ? 0x00 : c == 'X' ? 0x01 : c == 'Y' ? 0x02 : 0x03
        end
    end
    return codes
end

function _build_site_transfers(mps::RightCanonicalMPS)
    n = length(mps.tensors)
    transfers = Vector{NTuple{4,Matrix{ComplexF64}}}(undef, n)
    for k in 1:n
        T = ComplexF64.(mps.tensors[k])
        dl, _, dr = size(T)
        a = @view T[:, 1, :]
        b = @view T[:, 2, :]
        # M[(γ,δ), (α,β)] = ∑_{s,t} conj(T[α,s,γ]) * P[s,t] * T[β,t,δ]
        # Note: in column-major, kron(B, A) has [(γ,δ), (α,β)] = A[γ,α] * B[δ,β]
        # Here we want vec(E_next) where E_next = sum_{s,t} P[s,t] * T_s' * E * T_t
        # Since vec(X * E * Y) = kron(transpose(Y), X) * vec(E),
        # M[p] = sum_{s,t} P[s,t] * kron(transpose(T_t), adjoint(T_s))
        a_adj = collect(a')
        b_adj = collect(b')
        a_tr = collect(transpose(a))
        b_tr = collect(transpose(b))
        M_I = kron(a_tr, a_adj) .+ kron(b_tr, b_adj)
        M_X = kron(b_tr, a_adj) .+ kron(a_tr, b_adj)
        M_Y = im .* (kron(a_tr, b_adj) .- kron(b_tr, a_adj))
        M_Z = kron(a_tr, a_adj) .- kron(b_tr, b_adj)
        transfers[k] = (M_I, M_X, M_Y, M_Z)
    end
    return transfers
end

function _apply_site_by_code!(
    dst::Matrix{ComplexF64},
    M::NTuple{4,Matrix{ComplexF64}},
    src::Matrix{ComplexF64},
    col_codes::AbstractVector{UInt8},
    xor_val::UInt8=0x00,
)
    # 按 4 种 Pauli 码分桶，各做一次 BLAS GEMM
    for c in 0x00:0x03
        idxs = findall(x -> (x ⊻ xor_val) == c, col_codes)
        isempty(idxs) && continue
        mul!(@view(dst[:, idxs]), M[Int(c) + 1], @view(src[:, idxs]))
    end
    return dst
end

function _apply_site_right_by_code!(
    dst::Matrix{ComplexF64},
    M::NTuple{4,Matrix{ComplexF64}},
    src::Matrix{ComplexF64},
    col_codes::AbstractVector{UInt8},
)
    for c in 0x00:0x03
        idxs = findall(==(c), col_codes)
        isempty(idxs) && continue
        mul!(@view(dst[:, idxs]), transpose(M[Int(c) + 1]), @view(src[:, idxs]))
    end
    return dst
end

"""
    product_moments(mps::RightCanonicalMPS, h::PauliSum) -> Matrix{Float64}

批量收缩所有 1-body/2-body 项的交叉二阶矩 `⟨P(code_i XOR code_j)⟩`（仅在 QWC 对易对上代表 `⟨P_i P_j⟩`）。
利用前后缓存环境将复杂度从 O(L² n) 降至 O(n² L)，50 比特 L=2569 仅需亚秒级。
"""
function product_moments(mps::RightCanonicalMPS, h::PauliSum)
    m = length(h)
    n = h.nqubits
    ws = [weight(p) for p in h.terms]
    if !all(w -> w == 1 || w == 2, ws)
        # 通用回退（含高权重项时）
        moments = Matrix{Float64}(I, m, m)
        pairs = Tuple{Int,Int,PauliString}[]
        for i in 1:(m - 1), j in (i + 1):m
            qwc_commutes(h.terms[i], h.terms[j]) || continue
            _, prod_p = pauli_mul(h.terms[i], h.terms[j])
            push!(pairs, (i, j, prod_p))
        end
        vals = Vector{Float64}(undef, length(pairs))
        Threads.@threads for k in eachindex(pairs)
            vals[k] = expectation(mps, pairs[k][3])
        end
        @inbounds for k in eachindex(pairs)
            i, j, _ = pairs[k]
            moments[i, j] = vals[k]
            moments[j, i] = vals[k]
        end
        return moments
    end

    codes = _pauli_codes_matrix(h)
    transfers = _build_site_transfers(mps)

    # 前向与后向环境缓存：left[k] 尺寸 (dl_k^2, m)，right[k] 尺寸 (dl_k^2, m)
    left = Vector{Matrix{ComplexF64}}(undef, n + 1)
    right = Vector{Matrix{ComplexF64}}(undef, n + 1)
    left[1] = ones(ComplexF64, 1, m)
    for k in 1:n
        dr2 = size(transfers[k][1], 1)
        left[k + 1] = Matrix{ComplexF64}(undef, dr2, m)
        _apply_site_by_code!(left[k + 1], transfers[k], left[k], @view(codes[:, k]))
    end
    right[n + 1] = ones(ComplexF64, 1, m)
    for k in n:-1:1
        dl2 = size(transfers[k][1], 2)
        right[k] = Matrix{ComplexF64}(undef, dl2, m)
        _apply_site_right_by_code!(right[k], transfers[k], right[k + 1], @view(codes[:, k]))
    end

    first_site = [findfirst(!iszero, @view(codes[i, :])) for i in 1:m]
    moments = Matrix{Float64}(undef, m, m)

    # 并行遍历 (k, axis) 任务
    tasks = Tuple{Int,UInt8,Vector{Int}}[]
    for k in 1:n, axis in 0x01:0x03
        cols = findall(i -> first_site[i] == k && codes[i, k] == axis, 1:m)
        isempty(cols) || push!(tasks, (k, axis, cols))
    end

    Threads.@threads for (k, axis, cols) in tasks
        dr2 = size(transfers[k][1], 1)
        env = Matrix{ComplexF64}(undef, dr2, m)
        _apply_site_by_code!(env, transfers[k], left[k], @view(codes[:, k]), axis)

        rk1 = right[k + 1]
        for col in cols
            ws[col] == 1 || continue
            @inbounds for i in 1:m
                s = zero(ComplexF64)
                for r in 1:dr2
                    s += env[r, i] * rk1[r, i]
                end
                moments[i, col] = real(s)
            end
        end

        for j in (k + 1):n
            # 找出在位点 j 有第二支撑的 cols（按 axis2 归组，避免重复 GEMM）
            dr2_j = size(transfers[j][1], 1)
            rkj1 = right[j + 1]
            for axis2 in 0x01:0x03
                sub_cols = Int[]
                for col in cols
                    codes[col, j] == axis2 && push!(sub_cols, col)
                end
                isempty(sub_cols) && continue
                tmp = Matrix{ComplexF64}(undef, dr2_j, m)
                _apply_site_by_code!(tmp, transfers[j], env, @view(codes[:, j]), axis2)
                val_vec = Vector{Float64}(undef, m)
                @inbounds for i in 1:m
                    s = zero(ComplexF64)
                    for r in 1:dr2_j
                        s += tmp[r, i] * rkj1[r, i]
                    end
                    val_vec[i] = real(s)
                end
                for col in sub_cols
                    moments[:, col] .= val_vec
                end
            end
            # 推进 env 到 j+1（如果后面还有支撑点）
            if j < n
                next_env = Matrix{ComplexF64}(undef, dr2_j, m)
                _apply_site_by_code!(next_env, transfers[j], env, @view(codes[:, j]))
                env = next_env
            end
        end
    end

    return moments
end

"""
    evaluate_design(h, bases, shots, mu, moments, budget)

计算固定局域测量设计的理论逐项平均 RMSE、理论总误差 RMSE（含项间协方差）及对角/非对角方差分解。
"""
function evaluate_design(
    h::PauliSum,
    bases::Vector{<:PauliString},
    shots::Vector{Int},
    mu::Vector{Float64},
    moments::Matrix{Float64},
    budget::Int,
)
    sum(shots) == budget || throw(ArgumentError("shots sum $(sum(shots)) != budget $budget"))
    m = length(h)
    B = length(bases)
    covered = BitMatrix(undef, B, m)
    @inbounds for j in 1:B, i in 1:m
        covered[j, i] = qwc_commutes(h.terms[i], bases[j])
    end
    eff = vec(sum(covered .* shots; dims=1))
    all(>(0), eff) || throw(ArgumentError("uncovered Pauli term in design"))

    # overlap[i, k] = sum_{j: both i and k covered by basis j} shots[j]
    cov_f = Float64.(covered)
    shared = (cov_f .* Float64.(shots))' * cov_f
    cov_mat = (moments .- mu * mu') .* (shared ./ (Float64.(eff) * Float64.(eff)'))
    diag_var = diag(cov_mat)
    total_var = sum(cov_mat)

    return Dict{String,Any}(
        "num_unique_bases" => B,
        "bases_q0_first" => [String(b) for b in bases],
        "shots_per_basis" => copy(shots),
        "min_effective_shots" => minimum(eff),
        "objective" => sum(inv, eff),
        "theory_mean_term_rmse" => mean(sqrt.(max.(0.0, diag_var))),
        "theory_total_rmse" => sqrt(max(0.0, total_var)),
        "diagonal_variance" => sum(diag_var),
        "off_diagonal_variance" => total_var - sum(diag_var),
    )
end

"""
    random_shadow_theory(h, mu, moments, budget)

每发独立抽基时，随机 Pauli 与局域 Haar Classical Shadow 具有相同的交叉二阶矩与理论方差。
"""
function random_shadow_theory(
    h::PauliSum,
    mu::Vector{Float64},
    moments::Matrix{Float64},
    budget::Int,
)
    m = length(h)
    W = zeros(Float64, m, m)
    @inbounds for i in 1:m
        pi = h.terms[i]
        W[i, i] = 3.0^weight(pi)
        for j in (i + 1):m
            pj = h.terms[j]
            qwc_commutes(pi, pj) || continue
            # 任一重叠位轴不同则不满足 qwc_commutes -> 权重为 0；
            # 每个同轴重叠位贡献因子 3
            ov = count_ones((only(pi.xmask) | only(pi.zmask)) & (only(pj.xmask) | only(pj.zmask)))
            w = 3.0^ov
            W[i, j] = w
            W[j, i] = w
        end
    end
    diag_var = (diag(W) .- mu .^ 2) ./ budget
    total_var = (sum(W .* moments) - sum(mu)^2) / budget
    return Dict{String,Any}(
        "theory_mean_term_rmse" => mean(sqrt.(max.(0.0, diag_var))),
        "theory_total_rmse" => sqrt(max(0.0, total_var)),
        "diagonal_variance" => sum(diag_var),
        "off_diagonal_variance" => total_var - sum(diag_var),
    )
end

end # module MPSScalingExp
