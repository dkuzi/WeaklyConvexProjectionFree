# Test script: compares the penalized commutator formulation (src/graph_matching_synthetic.jl) with the original one,
# min ‖A - P B Pᵀ‖₁ (src/graph_matching_quadratic.jl), on the same instance, from the same starting point and with
# the same time limit, using both PPA and projected subgradient (PGD).
#
# Run from the project root:
#     julia --project=. test/graph_matching_commutator.jl [time_limit] [instance] [noise] [seed] [mu] [start]
#
#   time_limit: seconds for EACH of the four runs (default 60)
#   instance:   a number n (synthetic graph) or the name of a QAPLIB file, e.g. bur26a (matrix B is used)
#   mu:         penalty parameter (default 0.1)
#   start:      vertex (default) or barycenter
# e.g.  julia --project=. test/graph_matching_commutator.jl 60 20 0.0 0 0.1

include(joinpath(@__DIR__, "..", "src", "graph_matching_quadratic.jl"))   # both formulations; run blocks are skipped
using Printf

# average seconds per call of the Birkhoff LMO and of the projection, on a point as met by PGD
function time_oracles(S; repeats=5)
    g = S.grad_f!(zeros(size(S.x0)), S.x0)
    y = S.x0 .- g ./ norm(g)
    FrankWolfe.compute_extreme_point(S.lmo, g); project_birkhoff(copy(y))       # compile
    t_lmo = @elapsed for _ in 1:repeats; FrankWolfe.compute_extreme_point(S.lmo, g); end
    t_proj = @elapsed for _ in 1:repeats; project_birkhoff(copy(y)); end
    return t_lmo / repeats, t_proj / repeats
end

# ---------------------------------------------------------------------------------------------------
if abspath(PROGRAM_FILE) == @__FILE__
    time_limit = isempty(ARGS) ? 60.0 : parse(Float64, ARGS[1])
    instance   = length(ARGS) < 2 ? "20" : ARGS[2]
    noise      = length(ARGS) < 3 ? 0.0 : parse(Float64, ARGS[3])
    seed       = length(ARGS) < 4 ? 0 : parse(Int, ARGS[4])
    mu         = length(ARGS) < 5 ? 0.1 : parse(Float64, ARGS[5])
    start      = length(ARGS) < 6 ? "vertex" : ARGS[6]
    start in ("vertex", "barycenter") || error("start must be vertex or barycenter")

    n = tryparse(Int, instance)
    P = n === nothing ? planted_instance(read_qaplib(instance_path(instance))[2]; noise=noise, seed=seed) :
                        random_instance(n; noise=noise, seed=seed)

    original  = setup_quadratic_matching(P)
    penalized = setup_graph_matching(P; mu=mu)
    if start == "barycenter"
        x0 = fill(1 / P.n, P.n, P.n)
        original  = merge(original, (; x0))
        penalized = merge(penalized, (; x0))
    end

    t_lmo, t_proj = time_oracles(penalized)
    @printf("instance=%s  n=%d  noise=%g  seed=%d  mu=%g  start=%s\n", instance, P.n, noise, seed, mu, start)
    @printf("seconds per call: LMO %.2e, projection %.2e\n", t_lmo, t_proj)
    @printf("original:  rho=%.3g  G=%.3g  f_star=%s\n", original.rho, original.G, original.f_star)
    @printf("penalized: rho=%.3g  G=%.3g  f_star=%s\n\n", penalized.rho, penalized.G, penalized.f_star)

    # compile everything once, so that it does not count against the first run's time limit
    for S in (original, penalized)
        run_ppa(S, 0.5, nothing); run_pgd(S, 0.5, nothing)
    end

    outdir = joinpath(@__DIR__, "..", "output")
    tag = "$(instance)_$(noise)_$(seed)_$(start)"
    results = []
    for (form, S) in (("original", original), ("penalized", penalized)),
        (method, run) in (("PPA", run_ppa), ("PGD", run_pgd))

        suffix = form == "penalized" ? "_mu$(mu)" : ""
        file = joinpath(outdir, "commutator_test_$(form)$(suffix)_$(method)_$(tag).csv")
        seconds = @elapsed x = run(S, time_limit, file)
        Q = round_to_permutation(x)
        push!(results, (form, method, seconds, S.f(S.x0), S.f(x), original.f(Q), matching_accuracy(P, x)))
        println("finished $form $method")
    end

    # f(x0) and f(x) are in each formulation's own objective; the last two columns are comparable across rows
    @printf("\n%-10s %-6s %8s %12s %12s %18s %9s\n", "objective", "method", "time", "f(x0)", "f(x)",
            "‖A-QBQᵀ‖₁ rounded", "accuracy")
    for r in results
        @printf("%-10s %-6s %8.1f %12.4f %12.4f %18.4f %9.3f\n", r...)
    end
    @printf("planted permutation: ‖A-PBPᵀ‖₁ = %.4f\n", original.f(P.Pstar))
end
