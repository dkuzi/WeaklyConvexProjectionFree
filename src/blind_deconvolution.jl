#=
Blind deconvolution (Davis & Drusvyatskiy 2018, Section 5.2)

    f(x, y) = (1/m) Σᵢ |⟨uᵢ, x⟩⟨vᵢ, y⟩ - bᵢ|,   uᵢ ~ N(0, I_d1),  vᵢ ~ N(0, I_d2),
    bᵢ = ⟨uᵢ, x*⟩⟨vᵢ, y*⟩,  x*, y* uniform on the unit spheres.

The variable is the stacked vector z = [x; y] ∈ ℝ^{d1+d2}.

f is nonsmooth, nonconvex and ρ-weakly convex with ρ = max(λ_max(UᵀU), λ_max(VᵀV))/m:
from ⟨u,x+Δx⟩⟨v,y+Δy⟩ = ⟨u,x⟩⟨v,y⟩ + ⟨v,y⟩⟨u,Δx⟩ + ⟨u,x⟩⟨v,Δy⟩ + ⟨u,Δx⟩⟨v,Δy⟩ and
|⟨u,Δx⟩⟨v,Δy⟩| ≤ (⟨u,Δx⟩² + ⟨v,Δy⟩²)/2.

Minimizers (f* = 0) are the whole curve {(c x*, y*/c) : c ≠ 0}, so the solution set is
unbounded and x, y are only identifiable up to this scaling.
=#

struct BlindDeconvolution
    U::Matrix{Float64}        # m × d1, row i is uᵢ
    V::Matrix{Float64}        # m × d2, row i is vᵢ
    b::Vector{Float64}
    xstar::Vector{Float64}
    ystar::Vector{Float64}
    Ux::Vector{Float64}       # work buffers
    Vy::Vector{Float64}
end

function BlindDeconvolution(seed::Integer, d1::Integer, d2::Integer, m::Integer)
    rng = StableRNG(seed)
    U = randn(rng, m, d1)
    V = randn(rng, m, d2)
    xstar = normalize!(randn(rng, d1))
    ystar = normalize!(randn(rng, d2))
    b = (U * xstar) .* (V * ystar)
    return BlindDeconvolution(U, V, b, xstar, ystar, zeros(m), zeros(m))
end

dims(P::BlindDeconvolution) = (size(P.U, 2), size(P.V, 2))

# split z = [x; y] into views
function blocks(P::BlindDeconvolution, z)
    d1, d2 = dims(P)
    return view(z, 1:d1), view(z, d1+1:d1+d2)
end

solution(P::BlindDeconvolution) = vcat(P.xstar, P.ystar)

function (P::BlindDeconvolution)(z)
    x, y = blocks(P, z)
    mul!(P.Ux, P.U, x)
    mul!(P.Vy, P.V, y)
    return sum(i -> abs(P.Ux[i] * P.Vy[i] - P.b[i]), eachindex(P.b)) / length(P.b)
end

# Element of the Clarke subdifferential (sign(0) = 0 ∈ [-1, 1]):
#   ∂f(x, y) ∋ (1/m) Σᵢ sign(⟨uᵢ,x⟩⟨vᵢ,y⟩ - bᵢ) (⟨vᵢ,y⟩ uᵢ, ⟨uᵢ,x⟩ vᵢ)
function grad!(P::BlindDeconvolution, storage, z)
    x, y = blocks(P, z)
    gx, gy = blocks(P, storage)
    mul!(P.Ux, P.U, x)
    mul!(P.Vy, P.V, y)
    m = length(P.b)
    @inbounds for i in 1:m
        s = sign(P.Ux[i] * P.Vy[i] - P.b[i])
        P.Ux[i], P.Vy[i] = s * P.Vy[i], s * P.Ux[i]
    end
    mul!(gx, P.U', P.Ux, 1 / m, false)
    mul!(gy, P.V', P.Vy, 1 / m, false)
    return storage
end

# (f, grad!) closures in the form FrankWolfe.jl expects
oracles(P::BlindDeconvolution) = (z -> P(z), (storage, z) -> grad!(P, storage, z))

weak_convexity_modulus(P::BlindDeconvolution) =
    max(opnorm(P.U)^2, opnorm(P.V)^2) / length(P.b)

# Scale-invariant error ‖x yᵀ - x* y*ᵀ‖_F, zero exactly on the solution curve
function dist_to_solution(P::BlindDeconvolution, z)
    x, y = blocks(P, z)
    sq = dot(x, x) * dot(y, y) - 2 * dot(x, P.xstar) * dot(y, P.ystar) +
         dot(P.xstar, P.xstar) * dot(P.ystar, P.ystar)
    return sqrt(max(sq, 0.0))
end
