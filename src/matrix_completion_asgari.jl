# asgari_stochastic alone (no proximal point stages) on the robust matrix completion problem; heuristic, see
# asgari_run.jl.
#
# Run from the project root:
#     julia --project=. src/matrix_completion_asgari.jl [time_limit] [fraction] [seed] [batch] [bound] [remove_biases] [tight_tau] [mu_rel]
#
#   time_limit ... tight_tau: as in matrix_completion_stochastic.jl
#   mu_rel:  μ = mu_rel * ρ (default 1)
# e.g.  julia --project=. src/matrix_completion_asgari.jl 3600 1.0 0 10000 batch true true 0.5

include("matrix_completion_stochastic.jl")   # problem, batch oracle and setup; its own run block is not executed
include("asgari_run.jl")

if abspath(PROGRAM_FILE) == @__FILE__
    (; S, time_limit, seed, batchsize, tag, root) = stochastic_completion_setup(ARGS)
    bound = length(ARGS) < 5 ? "batch" : ARGS[5]
    G = bound == "batch" ? entry_batch_bound(S.P, batchsize) :
        bound == "full" ? S.G :
        startswith(bound, "batchx") ? parse(Float64, bound[7:end]) * entry_batch_bound(S.P, batchsize) :
        tryparse(Float64, bound) !== nothing ? parse(Float64, bound) :
        error("bound must be batch, full, batchx<factor> or a number")
    mu_rel = length(ARGS) < 8 ? 1.0 : parse(Float64, ARGS[8])
    mu = mu_rel * S.rho
    println("mu=$mu  R=$(S.R)  G=$G ($bound)  LMO calls of block t: ceil($((mu * S.R / G)^2) t)")

    x, _ = asgari_run(S.f, entry_batch_oracle(S.P, batchsize; seed=seed), S.lmo, S.x0, mu, S.R, G;
                      f_star=S.f_star, primal_tol=1e-2 * S.f(S.x0), time_limit=time_limit, check_every=1, verbose=true,
                      # not a distance: logs the training RMSE in the CSV column "dist_to_solution"
                      dist_to_solution=X -> rmse(S.P, X),
                      file_name=joinpath(root, "experiment_output", "matrix_completion_asgari_$(tag)_$(bound)_mu$(mu_rel).csv"))

    println("final f=$(S.f(x))  training RMSE=$(rmse(S.P, x))")
end
