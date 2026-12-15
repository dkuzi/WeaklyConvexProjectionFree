# Stochastic Frank-Wolfe baseline (stochastic_sfw.jl) for the low-rank metric learning problem, with the same pair list,
# batches and starting point as the stochastic PPA and PGD.
#
# Run from the project root:
#     julia --project=. src/metric_learning_stochastic_sfw.jl [time_limit] [seed] [batch] [momentum] [step] [key=value ...]
#
#   momentum: none (default), exp (FrankWolfe.jl's increasing momentum) or a constant in [0, 1)
#   step:     nonconvex (1/√(t+1), FrankWolfe.jl's default for this method, default) or agnostic (2/(t+2))
#   other arguments and options: see metric_learning_stochastic.jl (the option G is not used here)
# e.g.  julia --project=. src/metric_learning_stochastic_sfw.jl 3600 0 1024 exp agnostic

include("metric_learning_stochastic.jl")      # batch oracle and setup; its own run block is not executed

if abspath(PROGRAM_FILE) == @__FILE__
    (; S, time_limit, seed, batchsize, check, tag, root, opts, rest) = metric_stochastic_setup(ARGS)
    momentum = length(rest) < 1 ? "none" : rest[1]
    momentum_iterator = momentum == "none" ? nothing :
                        momentum == "exp"  ? FrankWolfe.ExpMomentumIterator() :
                                             FrankWolfe.ConstantMomentumIterator(parse(Float64, momentum))
    step = length(rest) < 2 ? "nonconvex" : rest[2]
    step in ("nonconvex", "agnostic") || error("step must be nonconvex or agnostic")
    line_search = step == "nonconvex" ? FrankWolfe.Nonconvex() : FrankWolfe.Agnostic()

    run_file = joinpath(root, "experiment_output", "metric_stochastic_sfw_$(tag)_mom$(momentum)_$(step).csv")
    monitor = make_monitor(S, run_file, opts)
    x, history = stochastic_frank_wolfe_baseline(S.f, metric_batch_oracle(S.P, batchsize; seed=seed), S.lmo, S.x0;
                                                 momentum_iterator=momentum_iterator, line_search=line_search,
                                                 time_limit=time_limit, check_every=check,
                                                 verbose=true, print_every=100,
                                                 dist_to_solution=monitor === nothing ? S.accuracy : monitor,
                                                 file_name=run_file)

    monitor === nothing || close(monitor)
    println("final f=$(S.f(x))  pair accuracy=$(S.accuracy(x))")
    report_test(S, x, run_file, opts)
end
