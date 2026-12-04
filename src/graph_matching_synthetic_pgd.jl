# Projected subgradient baseline for the synthetic graph matching problem in graph_matching_synthetic.jl.
# Same data, starting point, time limit (and stopping target, if f_star is known) as the PPA run there.
#
# Run from the project root (same arguments as graph_matching_synthetic.jl):
#     julia --project=. src/graph_matching_synthetic_pgd.jl [time_limit_in_seconds] [n] [noise] [seed] [mu]

include("graph_matching_synthetic.jl")      # problem definition; its own run block is not executed

if abspath(PROGRAM_FILE) == @__FILE__
    time_limit = isempty(ARGS) ? 3600.0 : parse(Float64, ARGS[1])
    n          = length(ARGS) < 2 ? 50 : parse(Int, ARGS[2])
    noise      = length(ARGS) < 3 ? 0.0 : parse(Float64, ARGS[3])
    seed       = length(ARGS) < 4 ? 0 : parse(Int, ARGS[4])

    mu         = length(ARGS) < 5 ? DEFAULT_MU : parse(Float64, ARGS[5])

    S = setup_graph_matching(n; noise=noise, seed=seed, mu=mu)
    println("n=$n  noise=$noise  f(x0)=$(S.f(S.x0))  f(Pstar)=$(S.f(S.P.Pstar))  mu=$mu")
    file = joinpath(@__DIR__, "..", "output", "graph_matching_pgd_$(n)_$(noise)_$(seed)_mu$(mu).csv")

    # Polyak step if f_star is known (exact instance), otherwise diminishing steps of length alpha0/√t.
    # Keep primal_tol equal to the one in graph_matching_synthetic.jl.
    x, history = projected_subgradient(S.f, S.grad_f!, S.x0, project_birkhoff;
                                       f_star=S.f_star, primal_tol=1e-2 * (S.f(S.x0) - S.f_lower), alpha0=1.0,
                                       max_iter=typemax(Int), time_limit=time_limit, verbose=true, print_every=10_000,
                                       log_every=1000, dist_to_solution=S.dist_to_solution, file_name=file)

    println("final f=$(S.f(x))  edge mismatch (rounded)=$(edge_mismatch(S.P, x))  accuracy=$(matching_accuracy(S.P, x))")
end
