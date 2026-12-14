# Stochastic Frank-Wolfe baseline (stochastic_sfw.jl) for the robust matrix completion problem, with the same data,
# batches and starting point as the stochastic PPA and PGD.
#
# Run from the project root:
#     julia --project=. src/matrix_completion_stochastic_sfw.jl [time_limit] [fraction] [seed] [batch] [momentum] [remove_biases] [tight_tau] [step]
#
#   batch:    share of Ω drawn at every iteration (default 0.1); 1 gives the exact subgradient
#   momentum: none (default), exp (FrankWolfe.jl's increasing momentum) or a constant in [0, 1)
#   step:     nonconvex (1/√(t+1), FrankWolfe.jl's default for this method, default) or agnostic (2/(t+2))
# e.g.  julia --project=. src/matrix_completion_stochastic_sfw.jl 3600 0.4 0 0.05 exp true true agnostic

include("matrix_completion_stochastic.jl")      # entry_batch_oracle and the setup; its own run block is not executed

if abspath(PROGRAM_FILE) == @__FILE__
    (; S, time_limit, seed, batchsize, tag, root) = stochastic_completion_setup(ARGS)
    momentum = length(ARGS) < 5 ? "none" : ARGS[5]
    momentum_iterator = momentum == "none" ? nothing :
                        momentum == "exp"  ? FrankWolfe.ExpMomentumIterator() :
                                             FrankWolfe.ConstantMomentumIterator(parse(Float64, momentum))
    step = length(ARGS) < 8 ? "nonconvex" : ARGS[8]
    step in ("nonconvex", "agnostic") || error("step must be nonconvex or agnostic")
    line_search = step == "nonconvex" ? FrankWolfe.Nonconvex() : FrankWolfe.Agnostic()

    x, history = stochastic_frank_wolfe_baseline(S.f, entry_batch_oracle(S.P, batchsize; seed=seed), S.lmo, S.x0;
                                                 momentum_iterator=momentum_iterator, line_search=line_search, f_star=S.f_star,
                                                 primal_tol=1e-2 * S.f(S.x0), time_limit=time_limit,
                                                 check_every=10, verbose=true, print_every=100,
                                                 dist_to_solution=X -> rmse(S.P, X),
                                                 file_name=joinpath(root, "output", "matrix_completion_stochastic_sfw_$(tag)_mom$(momentum)_$(step).csv"))

    println("final f=$(S.f(x))  training RMSE=$(rmse(S.P, x))")
end
