#=
Robust phase retrieval over the nuclear norm ball on the Amp_SLM 16x16 transmission matrix data

    min  f(Z) = (1/m) Σⱼ | |⟨aⱼ, vec Z⟩|² - yⱼ |    s.t.  ‖Z‖_* ≤ τ,   Z ∈ ℝ^{16×16}

aⱼ ∈ ℂ^256 is row j of the estimated transmission matrix, yⱼ the camera intensity at pixel j for one
test image. Since Z is real, |⟨aⱼ, z⟩|² = ⟨Re aⱼ, z⟩² + ⟨Im aⱼ, z⟩².

f is nonsmooth, nonconvex and ρ-weakly convex with ρ = 2 λ_max(Re(AᴴA))/m. The data is noisy, so
f* is unknown and f(Z*) > 0 at the true image Z*.

All functions accept Z either as a 16×16 matrix or as its column-major vectorization.
=#

using FrankWolfe
using LinearAlgebra
using MAT

struct AmpSLMPhaseRetrieval
    Ar::Matrix{Float64}        # m × n, real part of the selected rows of A
    Ai::Matrix{Float64}        # m × n, imaginary part
    y::Vector{Float64}         # m intensities
    Zstar::Matrix{Float64}     # true image with entries in [0, 1]
    u::Vector{Float64}         # work buffer for Ar*z
    v::Vector{Float64}         # work buffer for Ai*z
    rho::Float64               # weak convexity modulus
end

"""
    AmpSLMPhaseRetrieval(data_dir; image=1, m=4096, A_file="A_GS.mat")

Load the problem for test image `image` (1 to 5) from the folder `data_dir`, which must contain
`A_file`, `XH_test.mat` and `YH_squared_test.mat`. Only the `m` camera pixels (rows of A) with the
smallest calibration residual are kept; `m=65536` uses all of them.

The default `A_GS.mat` needs no rescaling: |A x|² matches the intensities for x = XH/255.
"""
function AmpSLMPhaseRetrieval(data_dir::AbstractString; image::Integer=1, m::Integer=4096,
                              A_file::AbstractString="A_GS.mat")
    read_var(file, name) = matopen(io -> read(io, name), joinpath(data_dir, file))

    residual = vec(read_var(A_file, "residual_vector"))
    1 <= m <= length(residual) || throw(ArgumentError("m must be in 1:$(length(residual))"))
    rows = partialsortperm(residual, 1:m)

    A = read_var(A_file, "A")[rows, :]
    Ar = Float64.(real.(A))
    Ai = Float64.(imag.(A))

    y = Float64.(read_var("YH_squared_test.mat", "YH_squared_test")[image, rows])
    x = read_var("XH_test.mat", "XH_test")[image, :] ./ 255
    side = isqrt(length(x))
    Zstar = reshape(x, side, side)

    # λ_max of the n × n matrix Σⱼ (Re aⱼ Re aⱼᵀ + Im aⱼ Im aⱼᵀ)
    rho = 2 * eigmax(Symmetric(Ar' * Ar + Ai' * Ai)) / m

    return AmpSLMPhaseRetrieval(Ar, Ai, y, Zstar, zeros(m), zeros(m), rho)
end

function (P::AmpSLMPhaseRetrieval)(Z)
    z = vec(Z)
    mul!(P.u, P.Ar, z)
    mul!(P.v, P.Ai, z)
    return sum(j -> abs(P.u[j]^2 + P.v[j]^2 - P.y[j]), eachindex(P.y)) / length(P.y)
end

# Element of the Clarke subdifferential (sign(0) = 0 ∈ [-1, 1]):
#   ∂f(z) ∋ (2/m) Σⱼ sⱼ (uⱼ Re aⱼ + vⱼ Im aⱼ),   uⱼ = ⟨Re aⱼ, z⟩,  vⱼ = ⟨Im aⱼ, z⟩,
#   sⱼ = sign(uⱼ² + vⱼ² - yⱼ)
# Note that 0 ∈ ∂f(0), so do not start an algorithm at Z = 0.
function grad!(P::AmpSLMPhaseRetrieval, storage, Z)
    z = vec(Z)
    mul!(P.u, P.Ar, z)
    mul!(P.v, P.Ai, z)
    @inbounds for j in eachindex(P.y)
        s = sign(P.u[j]^2 + P.v[j]^2 - P.y[j])
        P.u[j] *= s
        P.v[j] *= s
    end
    g = vec(storage)                                    # shares memory with storage
    mul!(g, P.Ar', P.u, 2 / length(P.y), false)
    mul!(g, P.Ai', P.v, 2 / length(P.y), true)
    return storage
end

oracles(P::AmpSLMPhaseRetrieval) = (Z -> P(Z), (storage, Z) -> grad!(P, storage, Z))

weak_convexity_modulus(P::AmpSLMPhaseRetrieval) = P.rho

# solutions are only identifiable up to sign
function dist_to_solution(P::AmpSLMPhaseRetrieval, Z)
    z, zstar = vec(Z), vec(P.Zstar)
    return min(norm(z - zstar), norm(z + zstar))
end

"""
    VectorizedNuclearNormLMO(radius, side)

Nuclear norm ball LMO for algorithms that store a `side × side` matrix as a vector. For matrix
iterates use `FrankWolfe.NuclearNormBallLMO(radius)` directly.
"""
struct VectorizedNuclearNormLMO{L<:FrankWolfe.LinearMinimizationOracle} <: FrankWolfe.LinearMinimizationOracle
    lmo::L
    side::Int
end

VectorizedNuclearNormLMO(radius::Real, side::Integer) =
    VectorizedNuclearNormLMO(FrankWolfe.NuclearNormBallLMO(float(radius)), Int(side))

function FrankWolfe.compute_extreme_point(lmo::VectorizedNuclearNormLMO, direction::AbstractVector; kwargs...)
    D = reshape(direction, lmo.side, lmo.side)
    return vec(Matrix(FrankWolfe.compute_extreme_point(lmo.lmo, D; kwargs...)))
end
