# Stochastic PPA (stochastic_ppa.jl) for the low-rank metric learning problem in metric_learning.jl: every subgradient
# call draws a new batch of pairs from the fixed pair list.
#
# Run from the project root:
#     julia --project=. src/metric_learning_stochastic.jl [time_limit] [seed] [batch] [key=value ...]
#
#   batch:    number of pairs drawn at every subgradient call (default 1024), or full for the whole list
#   seed:     seed of the batches (the pair list is fixed by data_seed)
#   options:  lambda   proximal parameter relative to the default 1/(2ρ): λ_p = lambda/(2ρ), 0 < lambda < 2, default 1
#             G        gradient bound used in the schedule (default: the rigorous worst-case bound of
#                      setup_metric_learning, which is far above the observed norms; a smaller value is a heuristic)
#             inner_iters  heuristic cap on the blocks per stage: min(scheduled, inner_iters); 0 (default) is the schedule
#             test_images  test images of the curve logged at every check in <run>_test_curve.csv (default 2000, 0: off);
#                      the column dist_to_solution then holds the test balanced accuracy. test=0 skips the final report
#             check_stages  with short stages (inner_iters), evaluate only at every check_stages-th stage end (default 1);
#                      evaluating f and the test curve costs more than a stage of a few blocks
#             check    evaluate f every `check` blocks (default 100); a check costs a pass over the eval_pairs pairs
#             problem: n_images npairs k radius tau margin data_seed eval_pairs (see setup_metric_learning)
# e.g.  julia --project=. src/metric_learning_stochastic.jl 3600 0 1024 radius=30 G=2

include("metric_learning.jl")      # problem definition and batch oracle; it has no run block

# --- command line: positional arguments first, then key=value options --------------------------------------------
function split_cli(args)
    pos, opts = String[], Dict{String,String}()
    for a in args
        if occursin('=', a)
            k, v = split(a, '='; limit=2)
            opts[k] = v
        else
            push!(pos, a)
        end
    end
    return pos, opts
end

cli_option(opts, key, default) = haskey(opts, key) ? parse(typeof(default), opts[key]) : default

# shared by metric_learning_stochastic_pgd.jl and ..._sfw.jl; `rest` are the method-specific positionals
function metric_stochastic_setup(args)
    pos, opts = split_cli(args)
    time_limit = length(pos) < 1 ? 3600.0 : parse(Float64, pos[1])
    seed       = length(pos) < 2 ? 0 : parse(Int, pos[2])
    batch      = length(pos) < 3 ? "" : pos[3]
    S = setup_metric_learning(; n_images=cli_option(opts, "n_images", 0), npairs=cli_option(opts, "npairs", 1_000_000),
                              k=haskey(opts, "k") ? parse(Int, opts["k"]) : nothing, radius=cli_option(opts, "radius", 20.0),
                              tau=cli_option(opts, "tau", 1.0), margin=cli_option(opts, "margin", 0.5),
                              data_seed=cli_option(opts, "data_seed", 0), eval_pairs=cli_option(opts, "eval_pairs", 10_000))
    npairs = length(S.P.I)
    batchsize = batch == "" ? min(1024, npairs) : batch == "full" ? npairs : parse(Int, batch)
    1 <= batchsize <= npairs || error("batch must lie between 1 and the number of pairs = $npairs, or be full")
    G = cli_option(opts, "G", S.G)
    check = cli_option(opts, "check", 100)
    d, k = size(S.x0)
    tag = "d$(d)_k$(k)_pairs$(npairs)_r$(S.radius)_tau$(S.P.tau)_m$(S.P.margin)_ds$(cli_option(opts, "data_seed", 0))_s$(seed)_batch$(batchsize)"
    root = joinpath(@__DIR__, "..")
    println("d=$d  k=$k  pairs=$npairs  batch=$batchsize  radius=$(S.radius)  rho=$(S.rho)  R=$(S.R)  G=$G  f(x0)=$(S.f(S.x0))")
    return (; S, time_limit, seed, batchsize, G, check, tag, root, opts, rest=pos[4:end])
end

# Test-set curve: the solvers call `dist_to_solution` with the iterate at every check (exactly once per row of their CSV,
# row 0 being x0), so it can evaluate the metric on a fixed subset of the test images and log it without any change to
# the solvers. Row i of <run>_test_curve.csv belongs to row i of the run's CSV. The evaluation happens inside the
# solver's clock; `eval_time_total` is the time spent in it so far, to subtract if wanted. Only for reporting: the
# returned point is still chosen by the training objective.
mutable struct TestMonitor
    X::Matrix{Float64}       # d×n test images, scaled like the training images
    y::Vector{Int}
    tau::Float64
    margin::Float64
    io::IO
    t0::Float64
    eval_time::Float64
    row::Int
end

function TestMonitor(S, run_file, n, seed)
    Xt, yt = load_fashion_mnist(S.folder; split=:test)
    Xt .*= S.x_scale
    keep = sort!(randperm(StableRNG(seed), size(Xt, 2))[1:min(n, size(Xt, 2))])
    io = open(replace(run_file, r"\.csv$" => "_test_curve.csv"), "w")
    println(io, "row,wall_time,eval_time_total,test_objective,test_balanced_accuracy,test_same_recall,test_diff_recall,test_images")
    return TestMonitor(Xt[:, keep], yt[keep], S.P.tau, S.P.margin, io, time(), 0.0, 0)
end

function (m::TestMonitor)(W)
    t = time()
    st = all_pair_statistics(transpose(W) * m.X, m.y, m.tau, m.margin)
    m.eval_time += time() - t
    r6(v) = round(v; digits=6)
    println(m.io, join((m.row, r6(time() - m.t0), r6(m.eval_time), r6(st.objective), r6(st.balanced_accuracy),
                        r6(st.same_recall), r6(st.diff_recall), size(m.X, 2)), ","))
    flush(m.io)
    m.row += 1
    return st.balanced_accuracy
end
Base.close(m::TestMonitor) = close(m.io)

# nothing (option test_images=0) or a TestMonitor on `test_images` fixed test images (default 2000); create it right
# before the solver starts, since its clock starts now
function make_monitor(S, run_file, opts)
    n = cli_option(opts, "test_images", 2000)
    return n > 0 ? TestMonitor(S, run_file, n, cli_option(opts, "data_seed", 0) + 2) : nothing
end

# test-set evaluation at the end of a run (option test=0 skips it); the summary goes next to the run's CSV, in <run>_test.csv
function report_test(S, x, run_file, opts)
    cli_option(opts, "test", 1) == 1 || return nothing
    res = evaluate_test(S, x)
    t = res.test
    println("test set ($(t.npairs) pairs, $(round(res.seconds; digits=1)) s):  rank(W)=$(res.rank)  ‖W‖*=$(round(res.nuclear_norm; digits=3))")
    println("  objective=$(round(t.objective; digits=5))  balanced accuracy=$(round(t.balanced_accuracy; digits=4))  " *
            "(same recall $(round(t.same_recall; digits=4)), different recall $(round(t.diff_recall; digits=4)))")
    open(replace(run_file, r"\.csv$" => "_test.csv"), "w") do io
        println(io, "rank,nuclear_norm,test_objective,test_balanced_accuracy,test_same_recall,test_diff_recall,test_accuracy,test_pairs,seconds")
        println(io, join(Any[res.rank, res.nuclear_norm, t.objective, t.balanced_accuracy, t.same_recall, t.diff_recall,
                             t.accuracy, t.npairs, res.seconds], ","))
    end
    return res
end

# ---------------------------------------------------------------------------------------------------
if abspath(PROGRAM_FILE) == @__FILE__
    (; S, time_limit, seed, batchsize, G, check, tag, root, opts) = metric_stochastic_setup(ARGS)
    lambda = cli_option(opts, "lambda", 1.0)
    inner_iters = cli_option(opts, "inner_iters", 0)
    check_stages = cli_option(opts, "check_stages", 1)
    println("lambda=$lambda  (prox parameter $(lambda / (2 * S.rho)), mu=$(S.rho * (2 / lambda - 1)))")

    run_file = joinpath(root, "experiment_output", "metric_stochastic_$(tag)_G$(round(G; sigdigits=3))$(lambda == 1 ? "" : "_lam$(lambda)")$(inner_iters > 0 ? "_inner$(inner_iters)" : "").csv")
    monitor = make_monitor(S, run_file, opts)
    x, history = proximal_point_stochastic(S.f, metric_batch_oracle(S.P, batchsize; seed=seed), S.x0, S.rho, S.lmo, S.R, G;
                                           time_limit=time_limit, check_every=check, seed=seed, lambda=lambda, inner_iters=inner_iters, check_stages=check_stages, verbose=true,
                                           # not a distance: logs the test balanced accuracy (the training pair accuracy with
                                           # test_images=0) in the CSV column "dist_to_solution"
                                           dist_to_solution=monitor === nothing ? S.accuracy : monitor,
                                           file_name=run_file)

    monitor === nothing || close(monitor)
    println("final f=$(S.f(x))  pair accuracy=$(S.accuracy(x))")
    report_test(S, x, run_file, opts)
end
