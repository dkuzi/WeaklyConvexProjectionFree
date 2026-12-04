# Projected subgradient baseline for the robust matrix completion problem in matrix_completion.jl.
# Same data, same τ, same stopping criterion and time limit as the proximal_point_staged run there.
#
# Run from the project root (same arguments as matrix_completion.jl):
#     julia --project=. src/matrix_completion_pgd.jl [time_limit_in_seconds] [fraction] [seed] [remove_biases] [tight_tau]

include("matrix_completion.jl")      # problem definition; its own run block is not executed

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
    println("tau=$(S.tau)  f(x0)=$(S.f(S.x0))")

    # Polyak step (f_star is known). Keep primal_tol equal to the one in matrix_completion.jl.
    x, history = projected_subgradient(S.f, S.grad_f!, S.x0, project_nuclear_ball; radius=S.tau,
                                       primal_tol=1e-2 * S.f(S.x0),
                                       f_star=S.f_star, max_iter=typemax(Int), time_limit=time_limit, verbose=true, print_every=100,
                                       # not a distance: logs the training RMSE in the CSV column "dist_to_solution"
                                       dist_to_solution=X -> rmse(S.P, X),
                                       file_name=joinpath(root, "output", "matrix_completion_movielens_pgd_$(fraction)_$(seed)$(suffix).csv"))

    println("final f=$(S.f(x))  training RMSE=$(rmse(S.P, x))  iterations=$(length(history))")
end
