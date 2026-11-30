#=
Matrix-based robust phase retrieval (matrix analogue of phase_retrieval.jl)

    f(X) = (1/m) Σᵢ |⟨Aᵢ, X⟩² - bᵢ|,   Aᵢ = (Gᵢ + Gᵢᵀ)/2 with Gᵢ ~ N(0, I_{d×d}),  bᵢ = ⟨Aᵢ, X*⟩²,

with ⟨A, X⟩ = tr(AᵀX) the Frobenius inner product and X* = x* x*ᵀ (rank-r generalization:
X* = U Uᵀ / r with U ∈ ℝ^{d×r} having orthonormal columns), so X* ⪰ 0 and tr(X*) = 1. Hence X* lies in the
spectraplex {X ⪰ 0, tr(X) = 1}, the feasible region of FrankWolfe.SpectraplexLMO(1.0, d).

Writing 𝒜 : X ↦ (⟨Aᵢ, X⟩)ᵢ, i.e. the m × d² matrix whose row i is vec(Aᵢ)ᵀ, this is the vector problem of
phase_retrieval.jl in dimension d² with sensing vectors vec(Aᵢ). Hence f is nonsmooth, nonconvex and ρ-weakly
convex with ρ = 2 λ_max(𝒜ᵀ𝒜)/m. Minimizers are ±X* with f* = 0; on the spectraplex only X* is feasible,
so the sign ambiguity of the vector formulation disappears. Identifiability needs m ≳ d(d+1)/2
(the dimension of the symmetric matrices).
=#

struct PhaseRetrievalMatrix
    A::Matrix{Float64}        # m × d², row i is vec(Aᵢ)ᵀ
    b::Vector{Float64}
    Xstar::Matrix{Float64}
    AX::Vector{Float64}       # work buffer for 𝒜(X)
    norm_A::Float64           # operator norm of 𝒜
    d::Int
end

function PhaseRetrievalMatrix(seed::Integer, d::Integer, m::Integer; rank::Integer=1)
    rng = StableRNG(seed)
    A = zeros(m, d * d)
    for i in 1:m
        G = randn(rng, d, d)
        A[i, :] = vec((G + G') / 2)                    # symmetric sensing matrix Aᵢ
    end
    U = Matrix(qr(randn(rng, d, rank)).Q)              # d × r, orthonormal columns
    Xstar = U * U' / rank                              # X* ⪰ 0, tr(X*) = 1, rank r
    b = (A * vec(Xstar)) .^ 2
    norm_A = opnorm(A)
    return PhaseRetrievalMatrix(A, b, Xstar, zeros(m), norm_A, d)
end

function (P::PhaseRetrievalMatrix)(X)
    mul!(P.AX, P.A, vec(X))
    return sum(i -> abs(P.AX[i]^2 - P.b[i]), eachindex(P.b)) / length(P.b)
end

# Element of the Clarke subdifferential (sign(0) = 0 ∈ [-1, 1]):
#   ∂f(X) ∋ (2/m) Σᵢ sign(⟨Aᵢ,X⟩² - bᵢ) ⟨Aᵢ,X⟩ Aᵢ     (symmetric, since every Aᵢ is)
function grad!(P::PhaseRetrievalMatrix, storage, X)
    mul!(P.AX, P.A, vec(X))
    @. P.AX = sign(P.AX^2 - P.b) * P.AX
    mul!(vec(storage), P.A', P.AX, 2 / length(P.b), false)
    return storage
end

oracles(P::PhaseRetrievalMatrix) = (X -> P(X), (storage, X) -> grad!(P, storage, X))

weak_convexity_modulus(P::PhaseRetrievalMatrix) = 2 * P.norm_A^2 / length(P.b)

# Frobenius distance; -X* is not PSD, and for X ⪰ 0 we have ‖X + X*‖ ≥ ‖X - X*‖ anyway
dist_to_solution(P::PhaseRetrievalMatrix, X) = norm(X - P.Xstar)
