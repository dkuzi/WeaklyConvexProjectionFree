# Robust matrix completion with the MCP loss on MovieLens (ml-latest-small):
#
#     min_{‖X‖* ≤ τ}  f(X) = Σ_{(i,j) ∈ Ω} φ(X_ij - M_ij),
#
#     φ(t) = a|t| - t²/(2γ)   if |t| ≤ γa,      φ(t) = γa²/2   otherwise.
#
# (`a` is the usual MCP parameter "λ"; renamed to avoid a clash with the prox parameter λ of the PPA.)
#
# Run from the project root:
#     julia --project=. src/matrix_completion.jl [time_limit_in_seconds] [fraction] [seed]
# e.g. one hour on a random 40% of the ratings:  julia --project=. src/matrix_completion.jl 3600 0.4
#
# The solver files are included directly, so the package module is not needed.

using FrankWolfe
using LinearAlgebra
using DelimitedFiles
using StableRNGs

include("asgari_strongly_convex.jl")
include("ppa_routine.jl")

struct MatrixCompletion
    m::Int                      # number of users
    n::Int                      # number of movies (only those with at least one rating)
    idx::Vector{Int}            # linear (column-major) indices of the observed entries Ω
    vals::Vector{Float64}       # observed values M_ij, shifted by -offset
    offset::Float64             # mean rating if centered, else 0; predicted rating = X_ij + offset
    a::Float64                  # MCP slope at 0
    gamma::Float64              # MCP concavity parameter
end

"""
    load_movielens(path; a=1.0, gamma=2.0, center=true, fraction=1.0, seed=0)

Read `ratings.csv` (userId, movieId, rating, timestamp) into a `MatrixCompletion` problem.
With `center=true` the mean rating is subtracted from all observations.

With `fraction < 1` only a uniformly random subset of that share of the ratings is kept (reproducible via `seed`).
Users and movies without any remaining rating are dropped, and the mean is taken over the subset.
"""
function load_movielens(path; a=1.0, gamma=2.0, center=true, fraction=1.0, seed=0)
    0 < fraction <= 1 || throw(ArgumentError("fraction must lie in (0, 1]"))
    data, _ = readdlm(path, ',', Float64; header=true)
    if fraction < 1
        N = size(data, 1)
        keep = sortperm(rand(StableRNG(seed), N))[1:max(1, round(Int, fraction * N))]
        data = data[sort!(keep), :]
    end
    users  = Int.(data[:, 1])
    movies = Int.(data[:, 2])
    ratings = data[:, 3]

    # map the ids (movie ids have large holes) to consecutive indices
    user_index  = Dict(id => k for (k, id) in enumerate(sort(unique(users))))
    movie_index = Dict(id => k for (k, id) in enumerate(sort(unique(movies))))
    m, n = length(user_index), length(movie_index)
    idx = [user_index[u] + m * (movie_index[v] - 1) for (u, v) in zip(users, movies)]
    allunique(idx) || error("duplicate (user, movie) pairs in $path")

    offset = center ? sum(ratings) / length(ratings) : 0.0
    return MatrixCompletion(m, n, idx, ratings .- offset, offset, a, gamma)
end

mcp(t, a, gamma)    = abs(t) <= gamma * a ? a * abs(t) - t^2 / (2 * gamma) : gamma * a^2 / 2
dmcp(t, a, gamma)   = sign(t) * max(a - abs(t) / gamma, 0.0)     # a subgradient (0 at t = 0)

"""
    oracles(P) -> (f, grad_f!)

Objective and subgradient oracle. `grad_f!(G, X)` overwrites all of `G` (zero outside Ω).
"""
function oracles(P::MatrixCompletion)
    function f(X)
        s = 0.0
        @inbounds for (k, i) in enumerate(P.idx)
            s += mcp(X[i] - P.vals[k], P.a, P.gamma)
        end
        return s
    end
    function grad_f!(G, X)
        fill!(G, 0.0)
        @inbounds for (k, i) in enumerate(P.idx)
            G[i] = dmcp(X[i] - P.vals[k], P.a, P.gamma)
        end
        return G
    end
    return f, grad_f!
end

"""
    rmse(P, X)

Root mean squared error of X on the observed (training) entries, in rating points.
"""
rmse(P::MatrixCompletion, X) = sqrt(sum(abs2(X[i] - v) for (i, v) in zip(P.idx, P.vals)) / length(P.idx))

"""
    interpolant_nuclear_norm(P)

‖P_Ω(M)‖*, the nuclear norm of the zero-filled observation matrix. That matrix fits all observations
exactly (f = 0 = min f, since φ ≥ 0), so any τ at least this large keeps a global minimizer of f feasible
and gives f_star = 0.
"""
function interpolant_nuclear_norm(P::MatrixCompletion)
    M = zeros(P.m, P.n)
    M[P.idx] .= P.vals
    return sum(svdvals!(M))
end

"""
    problem_constants(P, tau; tight_R=false, lambda=P.gamma / 2) -> (rho, R, G)

- rho = 1/γ : weak convexity modulus of f w.r.t. the Frobenius norm,
- G   = a√|Ω| : Lipschitz constant of f (every entry of a subgradient is at most a in absolute value),
- R   = 2τ  : Frobenius diameter bound of {‖X‖* ≤ τ}, so the feasible set lies in B(x_t, R) for every x_t ∈ X.

With `tight_R=true`, R is only large enough for B(x_t, R) to contain the solution y* of the prox subproblem
(not the whole feasible set). With μ = 1/λ - ρ, strong convexity and x_t ∈ X give
    f(y*) + |y* - x_t|²/(2λ) + μ/2 |y* - x_t|² ≤ f(x_t),   hence   |y* - x_t| ≤ 2G / (1/λ + μ).
Check that the inner solver's analysis allows this before relying on it. `lambda` must be the PPA's prox parameter.
"""
function problem_constants(P::MatrixCompletion, tau; tight_R=false, lambda=P.gamma / 2)
    rho = 1 / P.gamma
    G = P.a * sqrt(length(P.idx))
    R = tight_R ? min(2 * tau, 2 * G / (2 / lambda - rho)) : 2 * tau
    return rho, R, G
end

"""
    setup_matrix_completion(path; tau=nothing, a=1.0, gamma=2.0, center=true, fraction=1.0, seed=0)

Everything needed by `proximal_point` / `proximal_point_staged`.
By default τ = ‖P_Ω(M)‖* and `f_star = 0`. With a user-chosen smaller `tau` (low-rank regularization)
the optimal value is unknown and `f_star = nothing`.
"""
function setup_matrix_completion(path; tau=nothing, a=1.0, gamma=2.0, center=true, fraction=1.0, seed=0)
    P = load_movielens(path; a=a, gamma=gamma, center=center, fraction=fraction, seed=seed)
    tau_interp = interpolant_nuclear_norm(P)
    # tiny safety margin against round-off in the SVD
    tau = tau === nothing ? (1 + 1e-8) * tau_interp : float(tau)
    f_star = tau >= tau_interp ? 0.0 : nothing

    f, grad_f! = oracles(P)
    lmo = FrankWolfe.NuclearNormBallLMO(tau)
    rho, R, G = problem_constants(P, tau)
    x0 = zeros(P.m, P.n)
    return (; P, f, grad_f!, lmo, x0, tau, rho, R, G, f_star)
end

# ---------------------------------------------------------------------------------------------------
if abspath(PROGRAM_FILE) == @__FILE__
    time_limit = isempty(ARGS) ? 3600.0 : parse(Float64, ARGS[1])
    fraction   = length(ARGS) < 2 ? 1.0 : parse(Float64, ARGS[2])
    seed       = length(ARGS) < 3 ? 0 : parse(Int, ARGS[3])
    root = joinpath(@__DIR__, "..")

    S = setup_matrix_completion(joinpath(root, "ml-latest-small", "ratings.csv"); fraction=fraction, seed=seed)
    println("users=$(S.P.m)  movies=$(S.P.n)  observations=$(length(S.P.idx))")
    println("tau=$(S.tau)  rho=$(S.rho)  R=$(S.R)  G=$(S.G)  f(x0)=$(S.f(S.x0))")

    # inner_check_every is small on purpose: iteration t of the inner solver costs about t LMO calls
    # (one SVD each), and the inner solver can only stop at a check.
    x, history = proximal_point_staged(S.f, S.grad_f!, S.x0, S.rho, S.lmo, S.R, S.G;
                                       f_star=S.f_star, primal_tol=1e-1 * S.f(S.x0),
                                       time_limit=time_limit, inner_check_every=100, verbose=true,
                                       # not a distance: logs the training RMSE in the CSV column "dist_to_solution"
                                       dist_to_solution=X -> rmse(S.P, X),
                                       file_name=joinpath(root, "output", "matrix_completion_movielens_$(fraction)_$(seed).csv"))

    println("final f=$(S.f(x))  training RMSE=$(rmse(S.P, x))  outer iterations=$(length(history))")
end
