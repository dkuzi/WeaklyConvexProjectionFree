# Stochastic Frank-Wolfe baseline (stochastic_sfw.jl) for the penalized graph matching problem, with the same
# instances, row batches and starting point as the stochastic PPA and PGD.
#
# Run from the project root:
#     julia --project=. src/graph_matching_stochastic_sfw.jl [time_limit] [instance] [noise] [seed] [rows] [momentum] [mu] [step]
#
#   instance, rows: as in graph_matching_stochastic.jl
#   momentum: none (default), exp (FrankWolfe.jl's increasing momentum) or a constant in [0, 1)
#   step:     nonconvex (1/√(t+1), FrankWolfe.jl's default for this method, default) or agnostic (2/(t+2))
# e.g.  julia --project=. src/graph_matching_stochastic_sfw.jl 3600 200 0.05 0 50 exp

include("graph_matching_stochastic.jl")      # row_batch_oracle and the instances; its own run block is not executed

if abspath(PROGRAM_FILE) == @__FILE__
    time_limit = isempty(ARGS) ? 3600.0 : parse(Float64, ARGS[1])
    instance   = length(ARGS) < 2 ? "50" : ARGS[2]
    noise      = length(ARGS) < 3 ? 0.0 : parse(Float64, ARGS[3])
    seed       = length(ARGS) < 4 ? 0 : parse(Int, ARGS[4])

    P = stochastic_instance(instance; noise=noise, seed=seed)
    rows     = length(ARGS) < 5 ? max(1, P.n ÷ 4) : parse(Int, ARGS[5])
    momentum = length(ARGS) < 6 ? "none" : ARGS[6]
    mu       = length(ARGS) < 7 ? DEFAULT_MU : parse(Float64, ARGS[7])
    momentum_iterator = momentum == "none" ? nothing :
                        momentum == "exp"  ? FrankWolfe.ExpMomentumIterator() :
                                             FrankWolfe.ConstantMomentumIterator(parse(Float64, momentum))
    step = length(ARGS) < 8 ? "nonconvex" : ARGS[8]
    step in ("nonconvex", "agnostic") || error("step must be nonconvex or agnostic")
    line_search = step == "nonconvex" ? FrankWolfe.Nonconvex() : FrankWolfe.Agnostic()

    S = setup_graph_matching(P; mu=mu)
    name = first(splitext(basename(instance)))
    println("instance=$name  n=$(P.n)  noise=$noise  mu=$mu  rows=$rows  momentum=$momentum  f(x0)=$(S.f(S.x0))  f_star=$(S.f_star)")
    file = joinpath(@__DIR__, "..", "output", "graph_matching_stochastic_sfw_$(name)_$(noise)_$(seed)_rows$(rows)_mom$(momentum)_$(step)_mu$(mu).csv")

    x, history = stochastic_frank_wolfe_baseline(S.f, row_batch_oracle(P, rows; mu=mu, seed=seed), S.lmo, S.x0;
                                                 momentum_iterator=momentum_iterator, line_search=line_search, f_star=S.f_star,
                                                 primal_tol=1e-2 * (S.f(S.x0) - S.f_lower), time_limit=time_limit,
                                                 check_every=100, verbose=true,
                                                 dist_to_solution=S.dist_to_solution, file_name=file)

    mismatch, reference = edge_mismatch(P, x), edge_mismatch(P, P.Pstar)
    println("final f=$(S.f(x))  edge mismatch (rounded)=$mismatch  reference=$reference  ratio=$(mismatch / reference)  accuracy=$(matching_accuracy(P, x))")
end
