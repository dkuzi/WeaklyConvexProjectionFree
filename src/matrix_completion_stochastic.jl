# Stochastic PPA (stochastic_ppa.jl) for the robust matrix completion problem in matrix_completion.jl, sampling
# observed ratings: every subgradient call draws a new batch of the entries in Ω.
#
# Run from the project root:
#     julia --project=. src/matrix_completion_stochastic.jl [time_limit] [fraction] [seed] [batch] [bound] [remove_biases] [tight_tau] [lambda] [inner_iters]
#
#   fraction: share of the ratings that forms the problem (the data set Ω), as in matrix_completion.jl
#   batch:    number of ratings drawn from Ω at every subgradient call (default 10000, at most |Ω|), or full for all
#             of Ω, which gives the exact subgradient
#   lambda:   proximal parameter relative to the default 1/(2ρ), 0 < lambda < 2 (default 1; default: the same as 1);
#             the prox parameter is lambda/(2ρ), see proximal_point_stochastic
#   inner_iters: heuristic cap on the blocks per stage: min(scheduled, inner_iters); 0 (default) is the schedule
#   bound:    the G used in the schedule: batch (default, the worst-case bound of the batch gradients, needed for the
#             guarantee), full (the bound of the full gradient, shorter stages, heuristic), batchx0.1 (a fraction 0.1 of
#             the batch bound, heuristic) or a number (G itself, heuristic)
# e.g.  julia --project=. src/matrix_completion_stochastic.jl 3600 1.0 0 5000

include("matrix_completion.jl")      # problem definition; its own run block is not executed

"""
    entry_batch_oracle(P, batchsize; seed=0) -> stoch_grad!

Unbiased subgradient estimate of f(X) = Σ_Ω φ(X_ij - M_ij): `batchsize` entries of Ω are drawn without replacement at
every call and their part of the subgradient is scaled by |Ω| / batchsize. Drawing a batch costs O(batchsize).

Only the sampled average is noisy. The method of stochastic_ppa.jl needs f itself to be weakly convex, so rho = 1/γ
is unchanged (a single scaled batch would only be (|Ω| / batchsize)/γ weakly convex).
"""
function entry_batch_oracle(P::MatrixCompletion, batchsize; seed=0)
    N = length(P.idx)
    1 <= batchsize <= N || throw(ArgumentError("batchsize must lie between 1 and |Ω|"))
    rng = StableRNG(seed)
    order = collect(1:N)              # the first `batchsize` positions hold the current batch
    scale = N / batchsize
    function stoch_grad!(G, X)
        if batchsize < N              # partial Fisher-Yates shuffle
            @inbounds for i in 1:batchsize
                j = rand(rng, i:N)
                order[i], order[j] = order[j], order[i]
            end
        end
        fill!(G, 0.0)
        @inbounds for i in 1:batchsize
            k = order[i]
            e = P.idx[k]
            G[e] = scale * dmcp(X[e] - P.vals[k], P.a, P.gamma)
        end
        return G
    end
    return stoch_grad!
end

"""
    entry_batch_bound(P, batchsize)

Bound on the Frobenius norm of the estimates of `entry_batch_oracle`: √(|Ω| / batchsize) times a√|Ω|.
"""
entry_batch_bound(P::MatrixCompletion, batchsize) = P.a * length(P.idx) / sqrt(batchsize)

# command line arguments shared with matrix_completion_stochastic_pgd.jl (the fifth one differs)
function stochastic_completion_setup(args)
    time_limit = isempty(args) ? 3600.0 : parse(Float64, args[1])
    fraction   = length(args) < 2 ? 1.0 : parse(Float64, args[2])
    seed       = length(args) < 3 ? 0 : parse(Int, args[3])
    batch      = length(args) < 4 ? "" : args[4]
    remove_biases = length(args) < 6 ? false : parse(Bool, args[6])
    tight_tau     = length(args) < 7 ? false : parse(Bool, args[7])

    root = joinpath(@__DIR__, "..")
    S = setup_matrix_completion(joinpath(root, "ml-latest-small", "ratings.csv"); fraction=fraction, seed=seed,
                                remove_biases=remove_biases, tight_tau=tight_tau)
    N = length(S.P.idx)
    batchsize = batch == "" ? min(10_000, N) : batch == "full" ? N : parse(Int, batch)
    1 <= batchsize <= N || error("batch must lie between 1 and |Ω| = $N, or be full")
    tag = "$(fraction)_$(seed)_batch$(batchsize)" * (remove_biases ? "_nobias" : "") * (tight_tau ? "_tighttau" : "")
    println("users=$(S.P.m)  movies=$(S.P.n)  observations=$(length(S.P.idx))  batch=$batchsize  tau=$(S.tau)  f(x0)=$(S.f(S.x0))")
    return (; S, time_limit, seed, batchsize, tag, root)
end

# ---------------------------------------------------------------------------------------------------
if abspath(PROGRAM_FILE) == @__FILE__
    (; S, time_limit, seed, batchsize, tag, root) = stochastic_completion_setup(ARGS)
    bound = length(ARGS) < 5 ? "batch" : ARGS[5]
    G = bound == "batch" ? entry_batch_bound(S.P, batchsize) :
        bound == "full" ? S.G :
        startswith(bound, "batchx") ? parse(Float64, bound[7:end]) * entry_batch_bound(S.P, batchsize) :
        tryparse(Float64, bound) !== nothing ? parse(Float64, bound) :
        error("bound must be batch, full, batchx<factor> or a number")
    lambda = length(ARGS) < 8 || ARGS[8] == "default" ? 1.0 : parse(Float64, ARGS[8])
    inner_iters = length(ARGS) < 9 ? 0 : parse(Int, ARGS[9])
    println("rho=$(S.rho)  R=$(S.R)  G=$G ($bound)  lambda=$lambda  (prox parameter $(lambda / (2 * S.rho)), mu=$(S.rho * (2 / lambda - 1)))")

    x, history = proximal_point_stochastic(S.f, entry_batch_oracle(S.P, batchsize; seed=seed), S.x0, S.rho, S.lmo, S.R, G;
                                           f_star=S.f_star, primal_tol=1e-2 * S.f(S.x0), time_limit=time_limit,
                                           check_every=10, seed=seed, lambda=lambda, inner_iters=inner_iters, verbose=true,
                                           # not a distance: logs the training RMSE in the CSV column "dist_to_solution"
                                           dist_to_solution=X -> rmse(S.P, X),
                                           file_name=joinpath(root, "experiment_output", "matrix_completion_stochastic_$(tag)_$(bound)$(lambda == 1 ? "" : "_lam$(lambda)")$(inner_iters > 0 ? "_inner$(inner_iters)" : "").csv"))

    println("final f=$(S.f(x))  training RMSE=$(rmse(S.P, x))")
end
