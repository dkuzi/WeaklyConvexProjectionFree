# Robust matrix completion with the MCP loss on MovieLens (ml-latest-small):
#
#     min_{‖X‖* ≤ τ}  f(X) = Σ_{(i,j) ∈ Ω} φ(X_ij - M_ij),
#
#     φ(t) = a|t| - t²/(2γ)   if |t| ≤ γa,      φ(t) = γa²/2   otherwise.
#
# (`a` is the usual MCP parameter "λ"; renamed to avoid a clash with the prox parameter λ of the PPA.)
#
# Run from the project root:
#     julia --project=. src/matrix_completion.jl [time_limit_in_seconds] [fraction] [seed] [remove_biases] [tight_tau]
# e.g. one hour on a random 40% of the ratings:  julia --project=. src/matrix_completion.jl 3600 0.4
# with biases removed and the smallest τ:        julia --project=. src/matrix_completion.jl 3600 0.4 0 true true
#
# The solvers come from the package WeaklyConvexProjectionFree (activated by --project=.).

using WeaklyConvexProjectionFree
using FrankWolfe
using LinearAlgebra
using DelimitedFiles
using StableRNGs

struct MatrixCompletion
    m::Int                      # number of users
    n::Int                      # number of movies (only those with at least one rating)
    idx::Vector{Int}            # linear (column-major) indices of the observed entries Ω
    vals::Vector{Float64}       # observed values M_ij, minus offset (and minus the biases, if removed)
    offset::Float64             # mean rating if centered, else 0
    user_bias::Vector{Float64}  # zeros unless remove_biases
    movie_bias::Vector{Float64} # predicted rating = X_ij + offset + user_bias[i] + movie_bias[j]
    a::Float64                  # MCP slope at 0
    gamma::Float64              # MCP concavity parameter
end

"""
    fit_biases(idx, vals, m, n; reg=5.0, sweeps=30) -> (user_bias, movie_bias)

Ridge-regularised least squares fit of vals ≈ user_bias[i] + movie_bias[j] on the observed entries
(alternating minimization; `reg` > 0 shrinks the biases of users / movies with few ratings).
"""
function fit_biases(idx, vals, m, n; reg=5.0, sweeps=30)
    users  = [mod1(i, m) for i in idx]
    movies = [fld1(i, m) for i in idx]
    bu, bm = zeros(m), zeros(n)
    function update!(b, key, other, other_key)
        s, c = zeros(length(b)), zeros(length(b))
        for k in eachindex(vals)
            s[key[k]] += vals[k] - other[other_key[k]]
            c[key[k]] += 1
        end
        b .= s ./ (c .+ reg)
    end
    for _ in 1:sweeps
        update!(bu, users, bm, movies)
        update!(bm, movies, bu, users)
    end
    return bu, bm
end

"""
    load_movielens(path; a=1.0, gamma=2.0, center=true, fraction=1.0, seed=0, remove_biases=false, bias_reg=5.0)

Read `ratings.csv` (userId, movieId, rating, timestamp) into a `MatrixCompletion` problem.
With `center=true` the mean rating is subtracted from all observations.
With `remove_biases=true`, user and movie biases (see `fit_biases`) are subtracted as well, so that X only
completes the residuals. The biases are not part of the nuclear norm constraint.

With `fraction < 1` only a uniformly random subset of that share of the ratings is kept (reproducible via `seed`).
Users and movies without any remaining rating are dropped, and the mean is taken over the subset.
"""
function load_movielens(path; a=1.0, gamma=2.0, center=true, fraction=1.0, seed=0,
                        remove_biases=false, bias_reg=5.0)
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
    vals = ratings .- offset
    bu, bm = zeros(m), zeros(n)
    if remove_biases
        bu, bm = fit_biases(idx, vals, m, n; reg=bias_reg)
        vals .-= [bu[mod1(i, m)] + bm[fld1(i, m)] for i in idx]
    end
    return MatrixCompletion(m, n, idx, vals, offset, bu, bm, a, gamma)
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
    min_nuclear_norm(P; tol=1e-3, maxiter=2000, thr=20.0, relax=1.5, verbose=false) -> (upper, lower, X)

Smallest nuclear norm among all exact fits:  min ‖X‖*  s.t.  X_ij = M_ij on Ω,
computed by (over-relaxed) Douglas-Rachford splitting. This is the smallest τ for which f_star = 0.

- `upper` = ‖X‖* of the returned X, which fits the data exactly, so τ = `upper` is always safe.
- `lower` is a certified lower bound from the dual  max ⟨Λ, M⟩  s.t.  Λ zero outside Ω, ‖Λ‖₂ ≤ 1.
Stops when (upper - lower) / upper ≤ `tol` or after `maxiter` iterations (one m×m eigendecomposition each).
"""
function min_nuclear_norm(P::MatrixCompletion; tol=1e-3, maxiter=2000, thr=20.0, relax=1.5, verbose=false)
    Z = zeros(P.m, P.n)
    Z[P.idx] .= P.vals
    X_best = copy(Z)                      # the zero-filled matrix is a first exact fit
    upper, lower = sum(svdvals(X_best)), 0.0
    for it in 1:maxiter
        X = copy(Z)
        X[P.idx] .= P.vals                # projection onto the exact fits
        W = 2 .* X .- Z
        E = eigen(Symmetric(W * W'))      # singular value thresholding of W via W W'
        sv = sqrt.(max.(E.values, 0.0))
        shrink = [s > thr ? 1 - thr / s : 0.0 for s in sv]
        Y = E.vectors * (shrink .* (E.vectors' * W))
        if it % 10 == 0 || it == maxiter
            nuc = sum(svdvals(X))
            if nuc < upper
                upper = nuc
                X_best .= X
            end
            Lambda = zeros(P.m, P.n)
            Lambda[P.idx] .= (W[P.idx] .- Y[P.idx]) ./ thr
            lower = max(lower, dot(Lambda[P.idx], P.vals) / max(1.0, opnorm(Lambda)))
            verbose && it % 50 == 0 && println("min_nuclear_norm it=$it  upper=$upper  lower=$lower")
            (upper - lower) <= tol * upper && break
        end
        Z .+= relax .* (Y .- X)
    end
    return upper, lower, X_best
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
    setup_matrix_completion(path; tau=nothing, a=1.0, gamma=2.0, center=true, fraction=1.0, seed=0,
                            remove_biases=false, bias_reg=5.0, tight_tau=false, tau_tol=1e-3, verbose=false)

Everything needed by `proximal_point` / `proximal_point_staged`.
By default τ = ‖P_Ω(M)‖* and `f_star = 0`. With `tight_tau=true`, τ is instead the (numerically) smallest
nuclear norm of an exact fit, see `min_nuclear_norm`; still `f_star = 0`, but computing it takes a while.
With a user-chosen smaller `tau` (low-rank regularization) the optimal value is unknown and `f_star = nothing`.
"""
function setup_matrix_completion(path; tau=nothing, a=1.0, gamma=2.0, center=true, fraction=1.0, seed=0,
                                 remove_biases=false, bias_reg=5.0, tight_tau=false, tau_tol=1e-3, verbose=false)
    P = load_movielens(path; a=a, gamma=gamma, center=center, fraction=fraction, seed=seed,
                       remove_biases=remove_biases, bias_reg=bias_reg)
    tau_interp = tight_tau ? first(min_nuclear_norm(P; tol=tau_tol, verbose=verbose)) : interpolant_nuclear_norm(P)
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
    remove_biases = length(ARGS) < 4 ? false : parse(Bool, ARGS[4])
    tight_tau     = length(ARGS) < 5 ? false : parse(Bool, ARGS[5])
    suffix = (remove_biases ? "_nobias" : "") * (tight_tau ? "_tighttau" : "")
    root = joinpath(@__DIR__, "..")

    S = setup_matrix_completion(joinpath(root, "ml-latest-small", "ratings.csv"); fraction=fraction, seed=seed,
                                remove_biases=remove_biases, tight_tau=tight_tau, verbose=true)
    println("users=$(S.P.m)  movies=$(S.P.n)  observations=$(length(S.P.idx))")
    println("tau=$(S.tau)  rho=$(S.rho)  R=$(S.R)  G=$(S.G)  f(x0)=$(S.f(S.x0))")

    # inner_check_every is small on purpose: iteration t of the inner solver costs about t LMO calls
    # (one SVD each), and the inner solver can only stop at a check.
    x, history = proximal_point_staged(S.f, S.grad_f!, S.x0, S.rho, S.lmo, S.R, S.G;
                                       f_star=S.f_star, primal_tol=1e-2 * S.f(S.x0),
                                       time_limit=time_limit, inner_check_every=100, verbose=true,
                                       # not a distance: logs the training RMSE in the CSV column "dist_to_solution"
                                       dist_to_solution=X -> rmse(S.P, X),
                                       file_name=joinpath(root, "output", "matrix_completion_movielens_$(fraction)_$(seed)$(suffix).csv"))

    println("final f=$(S.f(x))  training RMSE=$(rmse(S.P, x))  outer iterations=$(length(history))")
end
