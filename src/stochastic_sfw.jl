# Baseline: FrankWolfe.jl's `stochastic_frank_wolfe`, run with the same batch oracles, logging and stopping rules as
# proximal_point_stochastic and projected_subgradient_stochastic. The iteration itself is the library's:
#
#     m_t = momentum * m_{t-1} + (1 - momentum) * g_t      (without momentum: m_t = g_t)
#     v_t = argmin_{v ∈ X} ⟨m_t, v⟩,    x_{t+1} = x_t - γ_t (x_t - v_t),    γ_t = 1 / √(t + 1) by default.
#
# Note: Frank-Wolfe methods assume a smooth objective. On the nonsmooth problems here this is a heuristic baseline
# without convergence guarantee.

"""
    BatchOracleObjective(f, stoch_grad!, storage)

The interface `stochastic_frank_wolfe` needs, on top of a batch gradient oracle `stoch_grad!(storage, x)`. The oracle
draws its own batches, so the batch size and the random number generator passed by FrankWolfe are not used.
"""
struct BatchOracleObjective{F,G,S} <: FrankWolfe.AbstractStochasticObjective
    f::F
    grad!::G
    storage::S
    xs::UnitRange{Int}          # not used: FrankWolfe only asks for it in a default argument
end

BatchOracleObjective(f, stoch_grad!, storage) = BatchOracleObjective(f, stoch_grad!, storage, 1:1)

function FrankWolfe.compute_gradient(obj::BatchOracleObjective, x; kwargs...)
    obj.grad!(obj.storage, x)
    return obj.storage
end

# FrankWolfe asks for the value in every iteration but does not use it for the step; f is evaluated in the callback
FrankWolfe.compute_value(obj::BatchOracleObjective, x; kwargs...) = NaN

FrankWolfe.compute_value_gradient(obj::BatchOracleObjective, x; kwargs...) =
    (NaN, FrankWolfe.compute_gradient(obj, x))

"""
    stochastic_frank_wolfe_baseline(f, stoch_grad!, lmo, x0; kwargs...)

Runs `FrankWolfe.stochastic_frank_wolfe` from `x0`. `f` is the exact objective, evaluated every `check_every`
iterations (and at the end) for logging, the best point and the optional target `f_star`.

- `momentum_iterator`: `nothing` (FrankWolfe's default), `FrankWolfe.ExpMomentumIterator()` or
  `FrankWolfe.ConstantMomentumIterator(m)`.
- `line_search`: an open-loop rule of FrankWolfe.jl; default `FrankWolfe.Nonconvex()`, its default for this method.

Returns `(x, history)`: the point reaching `f_star + primal_tol` if it is reached, otherwise the best checked point.
If `file_name` is given, one CSV row is written per check (plus row 0), with the columns of `projected_subgradient`.
"""
function stochastic_frank_wolfe_baseline(f, stoch_grad!, lmo, x0;
                                         momentum_iterator=nothing,
                                         line_search=FrankWolfe.Nonconvex(),
                                         f_star=nothing,
                                         primal_tol=1e-4,
                                         max_iter=typemax(Int),
                                         time_limit=Inf,
                                         check_every=100,
                                         dist_to_solution=nothing,
                                         file_name=nothing,
                                         verbose=false,
                                         print_every=10_000)
    max_iter >= 1 || throw(ArgumentError("max_iter must be at least 1"))
    t_start = time()
    dist(x) = dist_to_solution === nothing ? NaN : dist_to_solution(x)
    gap(fx) = f_star === nothing ? NaN : fx - f_star

    start   = Array{Float64}(x0)
    f_best  = Inf
    x_best  = copy(start)
    history = NamedTuple[]
    status  = :running
    iters   = 0
    step, gamma = NaN, NaN                 # of the latest step taken

    io = nothing
    if file_name !== nothing
        mkpath(dirname(file_name))
        io = open(file_name, "w")
        println(io, "iter,objective,primal_gap,step,step_size,dist_to_solution,time,best_objective")
    end

    function record(t, x)
        fx = f(x)
        if fx < f_best
            f_best = fx
            x_best .= x
        end
        push!(history, (iter=t, objective=fx, gap=gap(fx), step=step, step_size=gamma, time=time() - t_start))
        if io !== nothing
            r6(v) = round(v; digits=6)
            println(io, join((t, r6(fx), r6(gap(fx)), r6(step), gamma, r6(dist(x)), r6(time() - t_start), r6(f_best)), ","))
            flush(io)
        end
        return fx
    end

    # called by FrankWolfe with x_t before it is updated (state.t = t + 1), and once more at the end with the last x
    function callback(state, batch_size)
        if state.step_type == FrankWolfe.ST_LAST
            status == :primal_gap && return true            # already recorded
            status == :running && (status = state.t >= max_iter ? :max_iter : :time_limit)
            iters = state.t
            record(iters, state.x)
            return true
        end
        t = state.t - 1
        iters = t
        if t % check_every == 0
            fx = record(t, state.x)
            if f_star !== nothing && gap(fx) <= primal_tol
                status = :primal_gap
                return false                                # stop
            end
        end
        verbose && t % print_every == 0 && println("t=$t  best f=$f_best  step=$step")
        gamma = state.gamma
        step  = gamma * norm(state.d)                       # ‖x_{t+1} - x_t‖, d = x_t - v_t
        return true
    end

    try
        FrankWolfe.stochastic_frank_wolfe(BatchOracleObjective(f, stoch_grad!, zeros(size(start))), lmo, start;
                                          momentum_iterator=momentum_iterator, line_search=line_search,
                                          batch_size=1, max_iteration=max_iter - 1, timeout=time_limit, 
                                          callback=callback, verbose=false)
    finally
        io === nothing || close(io)
    end

    verbose && println("stochastic Frank-Wolfe stopped: $status after $iters iterations, best f=$f_best, $(round(time() - t_start; digits=2)) s")
    return x_best, history
end
