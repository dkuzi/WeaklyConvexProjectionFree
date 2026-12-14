# Stochastic projected subgradient (stochastic_pgd.jl) for the penalized graph matching problem, with the same
# instances, batches and starting point as the stochastic PPA in graph_matching_stochastic.jl.
#
# Run from the project root:
#     julia --project=. src/graph_matching_stochastic_pgd.jl [time_limit] [instance] [noise] [seed] [rows] [alpha0] [mu]
#
#   instance: a number n (synthetic graph), the name of a QAPLIB file, e.g. bur26a (matrix B is used), or
#             drosophila-<celltype>, e.g. drosophila-PN or drosophila-all (noise is ignored; seed sets the relabelling)
#   rows:     number of rows per batch (default n ÷ 4); n gives the exact subgradient
#   alpha0:   step factor, the first step has length about alpha0 before projection (default 1)
# e.g.  julia --project=. src/graph_matching_stochastic_pgd.jl 3600 200 0.05 0 50

include("graph_matching_stochastic.jl")      # row_batch_oracle and the instances; its own run block is not executed

if abspath(PROGRAM_FILE) == @__FILE__
    time_limit = isempty(ARGS) ? 3600.0 : parse(Float64, ARGS[1])
    instance   = length(ARGS) < 2 ? "50" : ARGS[2]
    noise      = length(ARGS) < 3 ? 0.0 : parse(Float64, ARGS[3])
    seed       = length(ARGS) < 4 ? 0 : parse(Int, ARGS[4])

    P = stochastic_instance(instance; noise=noise, seed=seed)
    rows   = length(ARGS) < 5 ? max(1, P.n ÷ 4) : parse(Int, ARGS[5])
    alpha0 = length(ARGS) < 6 ? 1.0 : parse(Float64, ARGS[6])
    mu     = length(ARGS) < 7 ? DEFAULT_MU : parse(Float64, ARGS[7])

    S = setup_graph_matching(P; mu=mu)
    gscale = norm(S.grad_f!(zeros(P.n, P.n), S.x0))      # one exact gradient, so all batch sizes use the same steps
    name = first(splitext(basename(instance)))
    println("instance=$name  n=$(P.n)  noise=$noise  mu=$mu  rows=$rows  alpha0=$alpha0  f(x0)=$(S.f(S.x0))  f_star=$(S.f_star)")
    file = joinpath(@__DIR__, "..", "output", "graph_matching_stochastic_pgd_$(name)_$(noise)_$(seed)_rows$(rows)_a$(alpha0)_mu$(mu).csv")

    x, history = projected_subgradient_stochastic(S.f, row_batch_oracle(P, rows; mu=mu, seed=seed), S.x0, project_birkhoff;
                                                  alpha0=alpha0, gscale=gscale, f_star=S.f_star,
                                                  primal_tol=1e-2 * (S.f(S.x0) - S.f_lower), time_limit=time_limit,
                                                  check_every=100, seed=seed, dist_to_solution=S.dist_to_solution,
                                                  file_name=file, verbose=true)

    mismatch, reference = edge_mismatch(P, x), edge_mismatch(P, P.Pstar)      # reference: planted / annotated pairing
    println("final f=$(S.f(x))  edge mismatch (rounded)=$mismatch  reference=$reference  ratio=$(mismatch / reference)  accuracy=$(matching_accuracy(P, x))")
end
