# One long run of `asgari_stochastic` (stochastic_ppa.jl) directly on f, shared by matrix_completion_asgari.jl and
# metric_learning_asgari.jl: no prox term and no stages, the ball B(x0, R) is centered at the start point and the solver
# runs until the time limit.
#
# Heuristic: asgari_stochastic is a method for μ-strongly convex functions, and f is only weakly convex. μ is therefore
# a free parameter without any guarantee. It sets the primal step 2/(μ(t+1)) and the number ⌈(μR/G)² t⌉ of LMO calls
# of block t: a larger μ means shorter steps and more LMO calls per gradient.

"""
    asgari_run(f, stoch_grad!, lmo, x0, mu, R, G; kwargs...) -> (x_best, f_best)

Returns the best point seen at a check (every `check_every` blocks). The CSV has the columns of
`proximal_point_stochastic`, so that both are read the same way; there is one stage, and `step` is NaN.
"""
function asgari_run(f, stoch_grad!, lmo, x0, mu, R, G; time_limit=Inf, check_every=100, f_star=nothing, primal_tol=1e-4,
                    dist_to_solution=nothing, file_name=nothing, verbose=false)
    mu > 0 && G > 0 || throw(ArgumentError("mu and G must be positive"))
    t_start = time()
    gap(fx) = f_star === nothing ? NaN : fx - f_star
    dist(x) = dist_to_solution === nothing ? NaN : dist_to_solution(x)
    r6(v) = round(v; digits=6)

    x_best = Array{Float64}(x0)
    f_best = f(x_best)

    io = nothing
    if file_name !== nothing
        mkpath(dirname(file_name))
        io = open(file_name, "w")
        println(io, "outer,primal_gap,step,inner_iters_total,lmo_calls_total,dist_to_solution,time,inner_iter,objective,best_objective")
    end
    function log_row(outer, fx, x, iter, lmo_calls)
        io === nothing && return
        println(io, join((outer, r6(gap(fx)), NaN, iter, lmo_calls, r6(dist(x)), r6(time() - t_start), iter, r6(fx),
                          r6(f_best)), ","))
        flush(io)
    end
    function check(state)
        fx = f(state.x)
        if fx < f_best
            f_best = fx
            x_best .= state.x
        end
        log_row(1, fx, state.x, state.iter, state.lmo_calls)
        verbose && println("block $(state.iter): lmo_calls=$(state.lmo_calls)  f=$fx  best=$f_best")
        return f_star !== nothing && gap(fx) <= primal_tol
    end

    try
        log_row(0, f_best, x_best, 0, 0)
        verbose && println("block 0: f=$f_best")
        _, stats = asgari_stochastic(stoch_grad!, lmo, x0, mu, R, G, typemax(Int);
                                     check_every=check_every, time_limit=time_limit - (time() - t_start), callback=check)
        verbose && println("done: blocks=$(stats.blocks)  lmo_calls=$(stats.lmo_calls)  timed_out=$(stats.timed_out)")
    finally
        io === nothing || close(io)
    end
    return x_best, f_best
end
