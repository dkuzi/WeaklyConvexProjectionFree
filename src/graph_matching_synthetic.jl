# Robust graph matching over the Birkhoff polytope, penalized commutator relaxation:
#
#     min_{P ∈ B_n}  f(P) = ‖A P - P B‖₁ (entrywise)  -  μ ‖P‖_F²,      B_n = {P ≥ 0, P1 = 1, Pᵀ1 = 1},  μ > 0.
#
# At a permutation the first term equals ‖A - P B Pᵀ‖₁ and the second is the constant -μn. f is 2μ-weakly convex.
# (The formulation min ‖A - P B Pᵀ‖₁ is in graph_matching_quadratic.jl.)
#
# Run from the project root:
#     julia --project=. src/graph_matching_synthetic.jl [time_limit_in_seconds] [n] [noise] [seed] [mu]

using WeaklyConvexProjectionFree
using FrankWolfe
using LinearAlgebra
using StableRNGs

const DEFAULT_MU = 0.1

struct GraphMatching
    n::Int
    A::Matrix{Float64}          # A - shift
    B::Matrix{Float64}          # B - shift
    mask::BitMatrix             # observed entries Ω of A (used by graph_matching_quadratic.jl only)
    shift::Float64
    Pstar::Union{Nothing,Matrix{Float64}}    # planted permutation (synthetic instances only)
end

"""
    GraphMatching(A, B; mask=trues(size(A)), shift=mean of B, Pstar=nothing)

Both matrices are shifted by the same constant. On the Birkhoff polytope 11ᵀP = P11ᵀ = 11ᵀ, so AP - PB and
A - P B Pᵀ are unchanged there, but ‖B - shift‖₂ (and with it G) is much smaller for adjacency matrices.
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
    oracles(P; mu=DEFAULT_MU) -> (f, grad_f!)

Objective and subgradient oracle: with S = sign(A X - X B), g = Aᵀ S - S Bᵀ - 2μ X. Valid for any n×n matrix X.
"""
function oracles(P::GraphMatching; mu=DEFAULT_MU)
    A, B = P.A, P.B
    f(X) = sum(abs, A * X .- X * B) - mu * sum(abs2, X)
    function grad_f!(G, X)
        S = sign.(A * X .- X * B)
        mul!(G, A', S)
        mul!(G, S, B', -1.0, 1.0)
        G .-= (2 * mu) .* X
        return G
    end
    return f, grad_f!
end

"""
    problem_constants(P; mu=DEFAULT_MU) -> (rho, R, G)

- rho = 2μ    : the ℓ1 term is convex and -μ‖X‖² is 2μ-weakly convex.
- R = √(2n)   : Frobenius diameter of B_n, so B_n ⊂ B(x_t, R) for every x_t ∈ B_n.
- G = n (‖A‖₂ + ‖B‖₂) + 2μ (√n + R) : bound on ‖subgradient‖_F on the balls B(x_t, R), where ‖X‖_F ≤ √n + R.
"""
function problem_constants(P::GraphMatching; mu=DEFAULT_MU)
    R = sqrt(2 * P.n)
    return 2 * mu, R, P.n * (opnorm(P.A) + opnorm(P.B)) + 2 * mu * (sqrt(P.n) + R)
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
    edge_mismatch(P, X)

‖A - Q B Qᵀ‖₁ on Ω for the permutation Q obtained by rounding X: matching quality, independent of μ.
"""
function edge_mismatch(P::GraphMatching, X)
    Q = round_to_permutation(X)
    return sum(abs, (Q * P.B * Q' .- P.A) .* P.mask)
end

"""
    setup_graph_matching(P::GraphMatching; mu=DEFAULT_MU)

Everything needed by `proximal_point` / `proximal_point_staged`. x0 is the vertex (permutation matrix) returned by
the LMO for the zero direction.
f ≥ -μ‖P‖² ≥ -μn =: f_lower on B_n. A planted permutation that fits exactly attains it, so then `f_star = -μn`;
otherwise the optimal value is unknown (`f_star = nothing`). Relative targets should use the gap f(x0) - f_lower.
"""
function setup_graph_matching(P::GraphMatching; mu=DEFAULT_MU)
    mu > 0 || throw(ArgumentError("mu must be positive"))
    all(P.mask) || throw(ArgumentError("the commutator formulation uses all entries"))
    f, grad_f! = oracles(P; mu=mu)
    lmo = FrankWolfe.BirkhoffPolytopeLMO()
    rho, R, G = problem_constants(P; mu=mu)
    x0 = Matrix(FrankWolfe.compute_extreme_point(lmo, zeros(P.n, P.n)))
    f_lower = -mu * P.n
    exact = P.Pstar !== nothing && sum(abs, P.A * P.Pstar .- P.Pstar * P.B) <= 1e-8
    f_star = exact ? f_lower : nothing
    dist_to_solution = P.Pstar === nothing ? nothing : X -> norm(X - P.Pstar)
    return (; P, mu, f, grad_f!, lmo, x0, rho, R, G, f_lower, f_star, dist_to_solution)
end

setup_graph_matching(n::Integer; mu=DEFAULT_MU, kwargs...) = setup_graph_matching(random_instance(n; kwargs...); mu=mu)

# ---------------------------------------------------------------------------------------------------
if abspath(PROGRAM_FILE) == @__FILE__
    time_limit = isempty(ARGS) ? 3600.0 : parse(Float64, ARGS[1])
    n          = length(ARGS) < 2 ? 50 : parse(Int, ARGS[2])
    noise      = length(ARGS) < 3 ? 0.0 : parse(Float64, ARGS[3])
    seed       = length(ARGS) < 4 ? 0 : parse(Int, ARGS[4])

    mu         = length(ARGS) < 5 ? DEFAULT_MU : parse(Float64, ARGS[5])

    S = setup_graph_matching(n; noise=noise, seed=seed, mu=mu)
    println("n=$n  noise=$noise  rho=$(S.rho)  R=$(S.R)  G=$(S.G)  f(x0)=$(S.f(S.x0))  f(Pstar)=$(S.f(S.P.Pstar))  mu=$mu")
    file = joinpath(@__DIR__, "..", "output", "graph_matching_$(n)_$(noise)_$(seed)_mu$(mu).csv")
    common = (time_limit=time_limit, inner_check_every=100, verbose=true,
              dist_to_solution=S.dist_to_solution, file_name=file)

    if S.f_star !== nothing     # exact instance: staged PPA on the primal gap
        x, history = proximal_point_staged(S.f, S.grad_f!, S.x0, S.rho, S.lmo, S.R, S.G;
                                           f_star=S.f_star, primal_tol=1e-2 * (S.f(S.x0) - S.f_lower), common...)
    else                        # unknown optimal value: PPA stopping on the step length
        # epsilon sets the inner accuracy σ = λε²/16 (λ = 1/(2ρ)). The default 1e-2 gives σ ≈ 1e-8, which is
        # out of reach, so choose epsilon such that σ is 2% of f(x0) - f_lower.
        epsilon = sqrt(16 * 0.02 * (S.f(S.x0) - S.f_lower) * 2 * S.rho)
        x, history = proximal_point(S.f, S.grad_f!, S.x0, S.rho, S.lmo, S.R, S.G; epsilon=epsilon, common...)
    end

    println("final f=$(S.f(x))  edge mismatch (rounded)=$(edge_mismatch(S.P, x))  accuracy=$(matching_accuracy(S.P, x))  outer iterations=$(length(history))")
end
