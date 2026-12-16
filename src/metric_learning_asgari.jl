# asgari_stochastic alone (no proximal point stages) on the low-rank metric learning problem; heuristic, see
# asgari_run.jl.
#
# Run from the project root:
#     julia --project=. src/metric_learning_asgari.jl [time_limit] [seed] [batch] [key=value ...]
#
#   time_limit, seed, batch: as in metric_learning_stochastic.jl
#   options: mu_rel   μ = mu_rel * ρ (default 1)
#            G        gradient bound (default: the rigorous bound of setup_metric_learning)
#            check    evaluate f every `check` blocks (default 100)
#            test_images, test and the problem options: as in metric_learning_stochastic.jl
# e.g.  julia --project=. src/metric_learning_asgari.jl 3600 0 1024 mu_rel=0.5 G=2

include("metric_learning_stochastic.jl")   # problem, setup and test-set monitor; its own run block is not executed
include("asgari_run.jl")

if abspath(PROGRAM_FILE) == @__FILE__
    (; S, time_limit, seed, batchsize, G, check, tag, root, opts) = metric_stochastic_setup(ARGS)
    mu_rel = cli_option(opts, "mu_rel", 1.0)
    mu = mu_rel * S.rho
    println("mu=$mu  R=$(S.R)  G=$G  LMO calls of block t: ceil($((mu * S.R / G)^2) t)")

    run_file = joinpath(root, "experiment_output", "metric_asgari_$(tag)_G$(round(G; sigdigits=3))_mu$(mu_rel).csv")
    monitor = make_monitor(S, run_file, opts)
    x, _ = asgari_run(S.f, metric_batch_oracle(S.P, batchsize; seed=seed), S.lmo, S.x0, mu, S.R, G;
                      time_limit=time_limit, check_every=check, verbose=true,
                      # not a distance: logs the test balanced accuracy (the training pair accuracy with test_images=0)
                      dist_to_solution=monitor === nothing ? S.accuracy : monitor,
                      file_name=run_file)

    monitor === nothing || close(monitor)
    println("final f=$(S.f(x))  pair accuracy=$(S.accuracy(x))")
    report_test(S, x, run_file, opts)
end
