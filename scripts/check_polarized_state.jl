#!/usr/bin/env julia
"""在 CPU 上验证极化态的 MPS 模拟和局域 Pauli 期望（对标 scripts/check_polarized_state.py）。"""

using LinearAlgebra
using Printf
using Test
using QuKitCore
using QuKitAer

const PART2_ROOT = abspath(joinpath(@__DIR__, ".."))
include(joinpath(PART2_ROOT, "src", "Part2.jl"))
using .Part2.Models

const ATOL = 1e-10
const NEAR_ZERO = 1e-3

function check_against_statevector()
    c = build_polarized_state(10)
    sv_ref = evolve(AerBackend(method=:statevector, device=:cpu, precision=Float64), c)
    mps = mps_from_circuit(c; precision=Float64, cutoff=1e-14)
    actual = mps_to_statevector(mps)

    ov = dot(sv_ref, actual)
    aligned = actual .* exp(-im * angle(ov))
    sv_err = maximum(abs.(aligned .- sv_ref))
    @test sv_err < ATOL

    h = build_all_to_all_1_2_body(10)
    expected = [expectation(sv_ref, p) for p in h.terms]
    actual_evs = [expectation(mps, p) for p in h.terms]
    ev_err = maximum(abs.(actual_evs .- expected))
    @test ev_err < ATOL

    @printf("n=10 态矢最大绝对误差（全局相位对齐后） %.3e\n", sv_err)
    @printf("n=10 全部 %d 项 Pauli 期望的最大绝对误差 %.3e\n", length(h), ev_err)
end

function summarize_large_state()
    n = 50
    mps = mps_from_circuit(build_polarized_state(n); precision=Float64, cutoff=1e-12)
    h = build_all_to_all_1_2_body(n)
    evs = Vector{Float64}(undef, length(h))
    Threads.@threads for i in eachindex(h.terms)
        evs[i] = expectation(mps, h.terms[i])
    end
    @test all(isfinite, evs)

    ws = [weight(p) for p in h.terms]
    for (label, mask) in (("一体", ws .== 1), ("二体", ws .== 2), ("合计", ws .> 0))
        cnt = count(i -> mask[i] && abs(evs[i]) <= NEAR_ZERO, eachindex(evs))
        tot = count(mask)
        @printf("n=%d %s近零方向（|⟨P⟩| ≤ %g） %d/%d (%.2f%%)\n",
                n, label, NEAR_ZERO, cnt, tot, 100 * cnt / tot)
    end

    # 单比特期望表 singles[q, axis] (axis: 1=X, 2=Y, 3=Z)
    axis_id(ch) = ch == 'X' ? 1 : ch == 'Y' ? 2 : 3
    singles = zeros(Float64, n, 3)
    for (i, p) in enumerate(h.terms)
        ws[i] == 1 || continue
        q = only(support(p))
        singles[q, axis_id(p[q])] = evs[i]
    end

    connected = Float64[]
    for (i, p) in enumerate(h.terms)
        ws[i] == 2 || continue
        qs = support(p)
        qs[2] == qs[1] + 1 || continue
        q1, q2 = qs[1], qs[2]
        c_val = evs[i] - singles[q1, axis_id(p[q1])] * singles[q2, axis_id(p[q2])]
        push!(connected, c_val)
    end
    nz_cnt = count(x -> abs(x) > ATOL, connected)
    max_c = maximum(abs, connected)
    @printf("n=%d 非零近邻连通关联（|C| > %g） %d/%d，最大 |C| = %.6g\n",
            n, ATOL, nz_cnt, length(connected), max_c)
    @test nz_cnt > 0
end

check_against_statevector()
summarize_large_state()
println("check_polarized_state.jl PASSED")
