# Stochastic projected subgradient (stochastic_pgd.jl) for the robust matrix completion problem, with the same data,
# batches and starting point as the stochastic PPA in matrix_completion_stochastic.jl.
#
# Run from the project root:
#     julia --project=. src/matrix_completion_stochastic_pgd.jl [time_limit] [fraction] [seed] [batch] [alpha0] [remove_biases] [tight_tau]
#
#   batch:  share of Ω drawn at every subgradient call (default 0.1); 1 gives the exact subgradient
#   alpha0: step factor, step size alpha0 / (‖g(x0)‖ √t) (default 10, suited to batch 0.1; tune it for each batch size)
# e.g.  julia --project=. src/matrix_completion_stochastic_pgd.jl 3600 0.4 0 0.05

include("matrix_completion_stochastic.jl")      # entry_batch_oracle and the setup; its own run block is not executed

if abspath(PROGRAM_FILE) == @__FILE__
    (; S, time_limit, seed, batchsize, tag, root) = stochastic_completion_setup(ARGS)
    alpha0 = length(ARGS) < 5 ? 10.0 : parse(Float64, ARGS[5])
    gscale = norm(S.grad_f!(zeros(size(S.x0)), S.x0))      # one exact gradient, so all batch sizes use the same steps

    # f_star is only a stopping target here: the steps are diminishing, not Polyak steps
    x, history = projected_subgradient_stochastic(S.f, entry_batch_oracle(S.P, batchsize; seed=seed), S.x0,
                                                  X -> project_nuclear_ball(X, S.tau);
                                                  alpha0=alpha0, gscale=gscale, f_star=S.f_star,
                                                  primal_tol=1e-2 * S.f(S.x0), time_limit=time_limit,
                                                  check_every=10, seed=seed, verbose=true, print_every=100,
                                                  dist_to_solution=X -> rmse(S.P, X),
                                                  file_name=joinpath(root, "output", "matrix_completion_stochastic_pgd_$(tag)_a$(alpha0).csv"))

    println("final f=$(S.f(x))  training RMSE=$(rmse(S.P, x))")
end
