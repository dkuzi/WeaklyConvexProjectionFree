# Stochastic projected subgradient (stochastic_pgd.jl) for the low-rank metric learning problem, with the same pair
# list, batches and starting point as the stochastic PPA in metric_learning_stochastic.jl.
#
# Run from the project root:
#     julia --project=. src/metric_learning_stochastic_pgd.jl [time_limit] [seed] [batch] [alpha0] [key=value ...]
#
#   alpha0:  step factor, step size alpha0 / (gscale √t) with gscale the norm of one batch subgradient (8192 pairs) at
#            x0, the same for all batch sizes (default: 0.1 · radius; tune it for each batch size)
#   rule=sqrt|adagrad|strong (option): the step rule, see projected_subgradient_stochastic: sqrt (default, the rule above),
#            adagrad (alpha0 / √(Σ‖g_s‖²)) or strong (1/(ρ t); alpha0 is not used)
#   other arguments and options: see metric_learning_stochastic.jl (the option G is not used here)
# e.g.  julia --project=. src/metric_learning_stochastic_pgd.jl 3600 0 1024 2

include("metric_learning_stochastic.jl")      # batch oracle and setup; its own run block is not executed

if abspath(PROGRAM_FILE) == @__FILE__
    (; S, time_limit, seed, batchsize, check, tag, root, opts, rest) = metric_stochastic_setup(ARGS)
    alpha0 = length(rest) < 1 ? 0.1 * S.radius : parse(Float64, rest[1])
    g0 = zeros(size(S.x0))
    metric_batch_oracle(S.P, min(8192, length(S.P.I)); seed=12345)(g0, S.x0)
    gscale = norm(g0)
    rule = get(opts, "rule", "sqrt")
    rule in ("sqrt", "adagrad", "strong") || error("rule must be sqrt, adagrad or strong")
    step_rule = rule == "sqrt" ? :sqrt : rule == "adagrad" ? :adagrad : :strongly_convex
    suffix = rule == "sqrt" ? "_a$(alpha0)" : rule == "adagrad" ? "_adagrad_a$(alpha0)" : "_strong"
    println("rule=$rule  alpha0=$alpha0  gscale=$gscale  mu=$(S.rho)")

    run_file = joinpath(root, "experiment_output", "metric_stochastic_pgd_$(tag)$(suffix).csv")
    monitor = make_monitor(S, run_file, opts)
    x, history = projected_subgradient_stochastic(S.f, metric_batch_oracle(S.P, batchsize; seed=seed), S.x0,
                                                  W -> project_nuclear_ball(W, S.radius);
                                                  alpha0=alpha0, gscale=gscale, step_rule=step_rule, mu=S.rho,
                                                  time_limit=time_limit, check_every=check, seed=seed,
                                                  verbose=true, print_every=100,
                                                  dist_to_solution=monitor === nothing ? S.accuracy : monitor,
                                                  file_name=run_file)

    monitor === nothing || close(monitor)
    println("final f=$(S.f(x))  pair accuracy=$(S.accuracy(x))")
    report_test(S, x, run_file, opts)
end
