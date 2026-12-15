# Stochastic projected subgradient (stochastic_pgd.jl) for the robust matrix completion problem, with the same data,
# batches and starting point as the stochastic PPA in matrix_completion_stochastic.jl.
#
# Run from the project root:
#     julia --project=. src/matrix_completion_stochastic_pgd.jl [time_limit] [fraction] [seed] [batch] [alpha0] [remove_biases] [tight_tau] [step_rule]
#
#   batch:  number of ratings drawn at every subgradient call (default 10000), or full
#   alpha0: step factor, step size alpha0 / (‖g(x0)‖ √t) (default 10; tune it for each batch size)
#   step_rule: sqrt (default, the rule above), adagrad (alpha0 / √(Σ‖g_s‖²)) or strong (1/(ρ t), alpha0 is not used),
#             see projected_subgradient_stochastic
# e.g.  julia --project=. src/matrix_completion_stochastic_pgd.jl 3600 1.0 0 5000

include("matrix_completion_stochastic.jl")      # entry_batch_oracle and the setup; its own run block is not executed

if abspath(PROGRAM_FILE) == @__FILE__
    (; S, time_limit, seed, batchsize, tag, root) = stochastic_completion_setup(ARGS)
    alpha0 = length(ARGS) < 5 ? 10.0 : parse(Float64, ARGS[5])
    gscale = norm(S.grad_f!(zeros(size(S.x0)), S.x0))      # one exact gradient, so all batch sizes use the same steps
    rule = length(ARGS) < 8 ? "sqrt" : ARGS[8]
    rule in ("sqrt", "adagrad", "strong") || error("step_rule must be sqrt, adagrad or strong")
    step_rule = rule == "sqrt" ? :sqrt : rule == "adagrad" ? :adagrad : :strongly_convex
    suffix = rule == "sqrt" ? "_a$(alpha0)" : rule == "adagrad" ? "_adagrad_a$(alpha0)" : "_strong"

    # f_star is only a stopping target here: the steps are diminishing, not Polyak steps
    x, history = projected_subgradient_stochastic(S.f, entry_batch_oracle(S.P, batchsize; seed=seed), S.x0,
                                                  X -> project_nuclear_ball(X, S.tau);
                                                  alpha0=alpha0, gscale=gscale, step_rule=step_rule, mu=S.rho, f_star=S.f_star,
                                                  primal_tol=1e-2 * S.f(S.x0), time_limit=time_limit,
                                                  check_every=10, seed=seed, verbose=true, print_every=100,
                                                  dist_to_solution=X -> rmse(S.P, X),
                                                  file_name=joinpath(root, "experiment_output", "matrix_completion_stochastic_pgd_$(tag)$(suffix).csv"))

    println("final f=$(S.f(x))  training RMSE=$(rmse(S.P, x))")
end
