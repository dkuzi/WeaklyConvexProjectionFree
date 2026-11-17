#=
Robust phase retrieval (Davis & Drusvyatskiy 2018, Section 5.1)

    f(x) = (1/m) Σᵢ |⟨aᵢ, x⟩² - bᵢ|,   aᵢ ~ N(0, I_d),  bᵢ = ⟨aᵢ, x*⟩²,  x* uniform on S^{d-1}

f is nonsmooth, nonconvex and ρ-weakly convex with ρ = 2 λ_max(AᵀA)/m, i.e.
f + (ρ/2)‖·‖² is convex. Minimizers are ±x* with f* = 0.
=#

struct PhaseRetrieval
    A::Matrix{Float64}        # m × d, row i is aᵢ
    b::Vector{Float64}
    xstar::Vector{Float64}
    Ax::Vector{Float64}       # work buffer for A*x
    norm_A::Float64
end

function PhaseRetrieval(seed::Integer, d::Integer, m::Integer)
    rng = StableRNG(seed)
    A = randn(rng, m, d)
    xstar = normalize!(randn(rng, d))
    b = (A * xstar) .^ 2
    norm_A = opnorm(A)
    return PhaseRetrieval(A, b, xstar, zeros(m), norm_A)
end

function (P::PhaseRetrieval)(x)
    mul!(P.Ax, P.A, x)
    return sum(i -> abs(P.Ax[i]^2 - P.b[i]), eachindex(P.b)) / length(P.b)
end

# Element of the Clarke subdifferential (sign(0) = 0 ∈ [-1, 1]):
#   ∂f(x) ∋ (2/m) Σᵢ sign(⟨aᵢ,x⟩² - bᵢ) ⟨aᵢ,x⟩ aᵢ
function grad!(P::PhaseRetrieval, storage, x)
    mul!(P.Ax, P.A, x)
    @. P.Ax = sign(P.Ax^2 - P.b) * P.Ax
    mul!(storage, P.A', P.Ax, 2 / length(P.b), false)
    return storage
end

oracles(P::PhaseRetrieval) = (x -> P(x), (storage, x) -> grad!(P, storage, x))

weak_convexity_modulus(P::PhaseRetrieval) = 2 * P.norm_A^2 / length(P.b)

# solutions are only identifiable up to sign
dist_to_solution(P::PhaseRetrieval, x) = min(norm(x - P.xstar), norm(x + P.xstar))


