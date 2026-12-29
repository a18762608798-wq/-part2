module Models

using LinearAlgebra
using Random
using QuKitCore

export ALPHABET,
       build_brickwall_state,
       build_polarized_state,
       sample_random_pauli_hamiltonian,
       build_all_to_all_1_2_body,
       sample_random_1_2_body,
       pauli_sum_from_labels

const ALPHABET = ('I', 'X', 'Y', 'Z')

"""
    build_brickwall_state(num_qubits::Int=10) -> Circuit

构造非平庸、易在 1D 链上制备的浅层纠缠态（2 层砖墙 CNOT + 确定性非 Clifford 旋转）。
"""
function build_brickwall_state(num_qubits::Int=10)
    c = Circuit(num_qubits)
    for k in 0:(num_qubits - 1)
        add!(c, RY(pi * (k + 1) / (num_qubits + 1)), k + 1)
    end
    for k in 0:2:(num_qubits - 2)
        add!(c, CX(), k + 1, k + 2)
    end
    for k in 1:2:(num_qubits - 2)
        add!(c, CX(), k + 1, k + 2)
    end
    for k in 0:(num_qubits - 1)
        add!(c, RZ(pi * (2 * k + 1) / (2 * num_qubits + 1)), k + 1)
        add!(c, RY(pi * (num_qubits - k) / (num_qubits + 2)), k + 1)
    end
    return c
end

"""
    build_polarized_state(num_qubits::Int=10; axes=nothing, seed::Int=137) -> Circuit

两轮非均匀 Ising 耦合（RZZ）与横场演化（RX），随后将各站点的极化轴转到不同方向。
若传入 `axes`（`num_qubits × 3` 单位方向矩阵），则按指定方向旋转（用于与 Python 基准精确对账）。
"""
function build_polarized_state(num_qubits::Int=10; axes=nothing, seed::Int=137)
    c = Circuit(num_qubits)
    for q in 1:num_qubits
        add!(c, RY(pi / 2), q)
    end

    for (layer, angle) in ((0, 0.35), (1, 0.23))
        for parity in (0, 1)
            for k in parity:2:(num_qubits - 2)
                coupling = angle + 0.17 * cos(1.7 * k + 0.8 * layer)
                add!(c, RZZ(coupling), k + 1, k + 2)
            end
        end
        for k in 0:(num_qubits - 1)
            add!(c, RX(0.87 + 0.31 * sin(1.3 * k + layer)), k + 1)
        end
    end

    if axes !== nothing
        size(axes) == (num_qubits, 3) ||
            throw(DimensionMismatch("expected ($num_qubits, 3) axes matrix"))
        for q in 1:num_qubits
            x, y, z = Float64(axes[q, 1]), Float64(axes[q, 2]), Float64(axes[q, 3])
            nrm = sqrt(x * x + y * y + z * z)
            x /= nrm; y /= nrm; z /= nrm
            add!(c, RY(-asin(clamp(z, -1.0, 1.0))), q)
            add!(c, RZ(atan(y, x)), q)
        end
    else
        rng = Xoshiro(seed)
        for q in 1:num_qubits
            x = (0.32 + 0.68 * rand(rng)) * (rand(rng, Bool) ? 1.0 : -1.0)
            y = (0.32 + 0.68 * rand(rng)) * (rand(rng, Bool) ? 1.0 : -1.0)
            z = (0.32 + 0.68 * rand(rng)) * (rand(rng, Bool) ? 1.0 : -1.0)
            nrm = sqrt(x * x + y * y + z * z)
            x /= nrm; y /= nrm; z /= nrm
            add!(c, RY(-asin(clamp(z, -1.0, 1.0))), q)
            add!(c, RZ(atan(y, x)), q)
        end
    end
    return c
end

function pauli_sum_from_labels(labels::AbstractVector{<:AbstractString})
    terms = [PauliString(String(s)) for s in labels]
    return PauliSum(terms, ones(Float64, length(terms)))
end

"""
    sample_random_pauli_hamiltonian(num_qubits::Int=10, num_terms::Int=1000; seed::Int=2026) -> PauliSum

从 4^n - 1 个非恒等 Pauli 串中无放回均匀随机抽取 `num_terms` 项，系数全为 1。
"""
function sample_random_pauli_hamiltonian(
    num_qubits::Int=10,
    num_terms::Int=1000;
    seed::Int=2026,
)
    total_non_id = (Int128(1) << (2 * num_qubits)) - 1
    1 <= num_terms <= total_non_id ||
        throw(ArgumentError("num_terms must be in [1, $total_non_id]"))

    rng = Xoshiro(seed)
    chosen = Set{Int128}()
    sizehint!(chosen, num_terms)
    while length(chosen) < num_terms
        push!(chosen, rand(rng, Int128(1):total_non_id))
    end

    labels = Vector{String}(undef, num_terms)
    buf = Vector{Char}(undef, num_qubits)
    for (idx_i, raw) in enumerate(chosen)
        val = raw
        for k in num_qubits:-1:1
            buf[k] = ALPHABET[(Int(val & 3)) + 1]
            val >>= 2
        end
        labels[idx_i] = String(buf)
    end
    sort!(labels)
    return pauli_sum_from_labels(labels)
end

"""
    build_all_to_all_1_2_body(num_qubits::Int=10) -> PauliSum

构造全连接 1-body + 2-body 局域算符全池（系数全为 1，物理正序）。
"""
function build_all_to_all_1_2_body(num_qubits::Int=10)
    labels = String[]
    sizehint!(labels, 3 * num_qubits + 9 * num_qubits * (num_qubits - 1) ÷ 2)
    buf = fill('I', num_qubits)
    for i in 1:num_qubits
        for p in ('X', 'Y', 'Z')
            buf[i] = p
            push!(labels, String(buf))
        end
        buf[i] = 'I'
    end
    for i in 1:(num_qubits - 1)
        for j in (i + 1):num_qubits
            for p1 in ('X', 'Y', 'Z'), p2 in ('X', 'Y', 'Z')
                buf[i] = p1
                buf[j] = p2
                push!(labels, String(buf))
            end
            buf[j] = 'I'
        end
        buf[i] = 'I'
    end
    sort!(labels)
    return pauli_sum_from_labels(labels)
end

"""
    sample_random_1_2_body(num_qubits::Int=10, num_terms::Int=100; seed::Int=2026) -> PauliSum

从全部 1-body + 2-body 局域 Pauli 算符池中无放回均匀随机抽取 `num_terms` 项，系数全为 1。
"""
function sample_random_1_2_body(
    num_qubits::Int=10,
    num_terms::Int=100;
    seed::Int=2026,
)
    full = build_all_to_all_1_2_body(num_qubits)
    pool_size = length(full)
    1 <= num_terms <= pool_size ||
        throw(ArgumentError("num_terms must be in [1, $pool_size]"))
    rng = Xoshiro(seed)
    idx = randperm(rng, pool_size)[1:num_terms]
    labels = sort!([String(full.terms[i]) for i in idx])
    return pauli_sum_from_labels(labels)
end

end # module Models
