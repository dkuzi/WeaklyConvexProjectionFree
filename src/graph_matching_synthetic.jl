# Robust graph matching (quadratic assignment) over the Birkhoff polytope:
#
#     min_{P ∈ B_n}  f(P) = Σ_{(i,j) ∈ Ω} |A_ij - (P B Pᵀ)_ij|,      B_n = {P ≥ 0, P1 = 1, Pᵀ1 = 1}.
#
# ℓ1 (convex) of a quadratic map: weakly convex and nonconvex. Ω is all entries by default.
#
# Run from the project root:
#     julia --project=. src/graph_matching_synthetic.jl [time_limit_in_seconds] [n] [noise] [seed]

using WeaklyConvexProjectionFree
using FrankWolfe
using LinearAlgebra
using StableRNGs

struct GraphMatching
    n::Int
    A::Matrix{Float64}          # A - shift
    B::Matrix{Float64}          # B - shift
    mask::BitMatrix             # observed entries Ω of A
    shift::Float64
    Pstar::Union{Nothing,Matrix{Float64}}    # planted permutation (synthetic instances only)
end

"""
    GraphMatching(A, B; mask=trues(size(A)), shift=mean of B, Pstar=nothing)

Both matrices are shifted by the same constant. On the Birkhoff polytope P11ᵀPᵀ = 11ᵀ, so
A - P B Pᵀ and hence f are unchanged there, but ‖B - shift‖₂ (and with it ρ and G) is much smaller
for adjacency matrices. Use `shift=0` for the unshifted formulation.
"""
function GraphMatching(A, B; mask=trues(size(A)), shift=sum(B) / length(B), Pstar=nothing)
    n = size(A, 1)
    size(A) == size(B) == size(mask) == (n, n) || throw(DimensionMismatch("A, B, mask must be n×n"))
    return GraphMatching(n, A .- shift, B .- shift, BitMatrix(mask), shift, Pstar)
end

"""
    random_instance(n; density=0.3, noise=0.05, seed=0)

B is the adjacency matrix of an Erdős-Rényi graph, A = Pstar B Pstarᵀ for a random permutation Pstar, after
which each vertex pair of A is flipped (edge added / removed) with probability `noise`.
"""
function random_instance(n; density=0.3, noise=0.05, seed=0)
    rng = StableRNG(seed)
    B = zeros(n, n)
    for j in 1:n, i in 1:j-1
        B[i, j] = B[j, i] = rand(rng) < density
    end
    perm = sortperm(rand(rng, n))
    Pstar = Matrix{Float64}(I, n, n)[perm, :]
    A = Pstar * B * Pstar'
    for j in 1:n, i in 1:j-1
        if rand(rng) < noise
            A[i, j] = A[j, i] = 1 - A[i, j]
        end
    end
    return GraphMatching(A, B; Pstar=Pstar)
end

"""
    oracles(P) -> (f, grad_f!)

Objective and subgradient oracle: with S = sign(X B Xᵀ - A) on Ω (0 elsewhere), g = S X Bᵀ + Sᵀ X B.
Both are valid for any n×n matrix X (also outside the polytope).
"""
function oracles(P::GraphMatching)
    A, B, mask = P.A, P.B, P.mask
    f(X) = sum(abs, (X * B * X' .- A) .* mask)
    function grad_f!(G, X)
        XB  = X * B
        XBt = X * B'
        S = sign.(XB * X' .- A) .* mask
        mul!(G, S, XBt)
        mul!(G, S', XB, 1.0, 1.0)
        return G
    end
    return f, grad_f!
end

"""
    problem_constants(P) -> (rho, R, G)

- rho = 2 √|Ω| ‖B‖₂ : f = ‖·‖₁ ∘ c with c(X + H) = c(X) + c'(X)H + H B Hᵀ (up to sign), and for every sign
  matrix S supported on Ω:  |⟨S, H B Hᵀ⟩| ≤ ‖S‖₂ ‖B‖₂ ‖H‖_F² ≤ √|Ω| ‖B‖₂ ‖H‖_F².
- R = √(2n)         : Frobenius diameter of B_n, so B_n ⊂ B(x_t, R) for every x_t ∈ B_n.
- G = 2 √|Ω| ‖B‖₂ (1 + R) : bound on ‖subgradient‖_F = ‖S X Bᵀ + Sᵀ X B‖_F on the balls B(x_t, R), where
  ‖X‖₂ ≤ 1 + R. (On B_n itself ‖X‖₂ = 1.)
"""
function problem_constants(P::GraphMatching)
    c = sqrt(count(P.mask)) * opnorm(P.B)
    R = sqrt(2 * P.n)
    return 2c, R, 2c * (1 + R)
end

"""
    round_to_permutation(X)

Permutation matrix closest to X (maximizes ⟨X, Q⟩), computed with the Birkhoff LMO.
"""
round_to_permutation(X) = Matrix(FrankWolfe.compute_extreme_point(FrankWolfe.BirkhoffPolytopeLMO(), -Matrix(X)))

"""
    matching_accuracy(P, X)

Share of vertices that the rounded X matches like Pstar (synthetic instances only).
"""
matching_accuracy(P::GraphMatching, X) = dot(round_to_permutation(X), P.Pstar) / P.n

"""
    setup_graph_matching(P::GraphMatching)

Everything needed by `proximal_point` / `proximal_point_staged`. x0 is the vertex (permutation
matrix) returned by the LMO for the zero direction. (The barycenter 11ᵀ/n is avoided: it is stationary if
B has constant row and column sums.)
f ≥ 0, so `f_star = 0` if the planted permutation fits exactly; otherwise the optimal value is unknown
(`f_star = nothing`, and f(Pstar) is only an upper bound).
"""
function setup_graph_matching(P::GraphMatching)
    f, grad_f! = oracles(P)
    lmo = FrankWolfe.BirkhoffPolytopeLMO()
    rho, R, G = problem_constants(P)
    x0 = Matrix(FrankWolfe.compute_extreme_point(lmo, zeros(P.n, P.n)))
    f_star = P.Pstar !== nothing && f(P.Pstar) <= 1e-8 ? 0.0 : nothing
    dist_to_solution = P.Pstar === nothing ? nothing : X -> norm(X - P.Pstar)
    return (; P, f, grad_f!, lmo, x0, rho, R, G, f_star, dist_to_solution)
end

setup_graph_matching(n::Integer; kwargs...) = setup_graph_matching(random_instance(n; kwargs...))

# ---------------------------------------------------------------------------------------------------
if abspath(PROGRAM_FILE) == @__FILE__
    time_limit = isempty(ARGS) ? 3600.0 : parse(Float64, ARGS[1])
    n          = length(ARGS) < 2 ? 50 : parse(Int, ARGS[2])
    noise      = length(ARGS) < 3 ? 0.0 : parse(Float64, ARGS[3])
    seed       = length(ARGS) < 4 ? 0 : parse(Int, ARGS[4])

    S = setup_graph_matching(n; noise=noise, seed=seed)
    println("n=$n  noise=$noise  rho=$(S.rho)  R=$(S.R)  G=$(S.G)  f(x0)=$(S.f(S.x0))  f(Pstar)=$(S.f(S.P.Pstar))")
    file = joinpath(@__DIR__, "..", "output", "graph_matching_$(n)_$(noise)_$(seed).csv")
    common = (time_limit=time_limit, inner_check_every=100, verbose=true,
              dist_to_solution=S.dist_to_solution, file_name=file)

    if S.f_star !== nothing     # exact instance: staged PPA on the primal gap
        x, history = proximal_point_staged(S.f, S.grad_f!, S.x0, S.rho, S.lmo, S.R, S.G;
                                           f_star=S.f_star, primal_tol=1e-2 * S.f(S.x0), common...)
    else                        # unknown optimal value: PPA stopping on the step length
        # epsilon sets the inner accuracy σ = λε²/16 (λ = 1/(2ρ)). The default 1e-2 gives σ ≈ 1e-8, which is
        # out of reach, so choose epsilon such that σ is 2% of f(x0).
        epsilon = sqrt(16 * 0.02 * S.f(S.x0) * 2 * S.rho)
        x, history = proximal_point(S.f, S.grad_f!, S.x0, S.rho, S.lmo, S.R, S.G; epsilon=epsilon, common...)
    end

    println("final f=$(S.f(x))  f(rounded)=$(S.f(round_to_permutation(x)))  accuracy=$(matching_accuracy(S.P, x))  outer iterations=$(length(history))")
end
