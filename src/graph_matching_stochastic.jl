# Stochastic PPA (stochastic_ppa.jl) for the penalized graph matching problem, sampling rows of the residual AP - PB.
#
# Run from the project root:
#     julia --project=. src/graph_matching_stochastic.jl [time_limit] [instance] [noise] [seed] [rows] [bound] [mu]
#
#   instance: a number n (synthetic graph), the name of a QAPLIB file, e.g. bur26a (matrix B is used), or
#             drosophila-<celltype>, e.g. drosophila-PN or drosophila-all (noise is ignored; seed sets the relabelling)
#   rows:     number of rows per batch (default n ÷ 4); n gives the exact subgradient
#   bound:    the G used in the schedule: batch (default, the worst-case bound of the batch gradients, needed for the
#             guarantee) or full (the bound of the full gradient, shorter stages, heuristic)
# e.g.  julia --project=. src/graph_matching_stochastic.jl 3600 200 0.05 0 50

include("graph_matching_drosophila.jl")   # all instances (it includes graph_matching.jl); run blocks are skipped

"""
    row_batch_oracle(P, rows; mu=DEFAULT_MU, seed=0) -> stoch_grad!

Unbiased subgradient estimate of ‖A X - X B‖₁ - μ‖X‖²: `rows` rows I of the residual are drawn without replacement
at every call and their part of the subgradient is scaled by n / rows. The penalty is exact.
"""
function row_batch_oracle(P::GraphMatching, rows; mu=DEFAULT_MU, seed=0)
    n, A, B = P.n, P.A, P.B
    1 <= rows <= n || throw(ArgumentError("rows must lie between 1 and n"))
    rng = StableRNG(seed)
    function stoch_grad!(G, X)
        I = rows == n ? collect(1:n) : sortperm(rand(rng, n))[1:rows]
        AI = A[I, :]
        S = sign.(AI * X .- X[I, :] * B)
        c = n / rows
        mul!(G, AI', S, c, 0.0)
        G[I, :] .-= c .* (S * B')
        G .-= (2 * mu) .* X
        return G
    end
    return stoch_grad!
end

"""
    row_batch_bound(P, rows; mu=DEFAULT_MU)

Bound on the norm of the estimates of `row_batch_oracle` on the balls B(x_t, R): the ℓ1 part of the bound of
`problem_constants` grows by √(n / rows).
"""
function row_batch_bound(P::GraphMatching, rows; mu=DEFAULT_MU)
    R = sqrt(2 * P.n)
    return sqrt(P.n / rows) * P.n * (opnorm(P.A) + opnorm(P.B)) + 2 * mu * (sqrt(P.n) + R)
end

"""
    stochastic_instance(instance; noise=0.0, seed=0)

The instance named on the command line of the stochastic scripts, see above.
"""
function stochastic_instance(instance; noise=0.0, seed=0)
    startswith(instance, "drosophila-") && return drosophila_instance(chopprefix(instance, "drosophila-"); seed=seed)
    n = tryparse(Int, instance)
    n === nothing && return planted_instance(read_qaplib(instance_path(instance))[2]; noise=noise, seed=seed)
    return random_instance(n; noise=noise, seed=seed)
end

# ---------------------------------------------------------------------------------------------------
if abspath(PROGRAM_FILE) == @__FILE__
    time_limit = isempty(ARGS) ? 3600.0 : parse(Float64, ARGS[1])
    instance   = length(ARGS) < 2 ? "50" : ARGS[2]
    noise      = length(ARGS) < 3 ? 0.0 : parse(Float64, ARGS[3])
    seed       = length(ARGS) < 4 ? 0 : parse(Int, ARGS[4])

    P = stochastic_instance(instance; noise=noise, seed=seed)
    rows  = length(ARGS) < 5 ? max(1, P.n ÷ 4) : parse(Int, ARGS[5])
    bound = length(ARGS) < 6 ? "batch" : ARGS[6]
    mu    = length(ARGS) < 7 ? DEFAULT_MU : parse(Float64, ARGS[7])
    bound in ("batch", "full") || error("bound must be batch or full")

    S = setup_graph_matching(P; mu=mu)
    G = bound == "batch" ? row_batch_bound(P, rows; mu=mu) : S.G
    name = first(splitext(basename(instance)))
    println("instance=$name  n=$(P.n)  noise=$noise  mu=$mu  rows=$rows  G=$G ($bound)  f(x0)=$(S.f(S.x0))  f_star=$(S.f_star)")
    file = joinpath(@__DIR__, "..", "output", "graph_matching_stochastic_$(name)_$(noise)_$(seed)_rows$(rows)_$(bound)_mu$(mu).csv")

    x, history = proximal_point_stochastic(S.f, row_batch_oracle(P, rows; mu=mu, seed=seed), S.x0, S.rho, S.lmo, S.R, G;
                                           f_star=S.f_star, primal_tol=1e-2 * (S.f(S.x0) - S.f_lower),
                                           time_limit=time_limit, check_every=100, seed=seed,
                                           dist_to_solution=S.dist_to_solution, file_name=file, verbose=true)

    mismatch, reference = edge_mismatch(P, x), edge_mismatch(P, P.Pstar)      # reference: planted / annotated pairing
    println("final f=$(S.f(x))  edge mismatch (rounded)=$mismatch  reference=$reference  ratio=$(mismatch / reference)  accuracy=$(matching_accuracy(P, x))")
end
