# Stochastic (mini-batch) projected subgradient method. Kept separate from projected_subgradient.jl: the exact
# objective is evaluated only at checks, so that a cheap batch gradient is not followed by a full evaluation of f.

"""
    projected_subgradient_stochastic(f, stoch_grad!, x0, project; kwargs...)

    x_{t+1} = project(x_t - α_t g_t),   α_t = alpha0 / (gscale √t),

where `stoch_grad!(storage, x)` writes an unbiased estimate of a subgradient. `gscale` is a fixed gradient norm that
sets the step scale (default: the norm of one separate draw at x0). The step deliberately does not depend on ‖g_t‖,
which would bias it. The projection is exact and applied at every iteration.

`step_rule` selects other (heuristic) step sizes:
- `:sqrt` (default): the rule above;
- `:adagrad`: AdaGrad-Norm, α_t = alpha0 / √(Σ_{s≤t} ‖g_s‖²), which does depend on the gradients (no `gscale` needed);
  the first step has length alpha0;
- `:strongly_convex`: α_t = 1 / (mu t) with the modulus `mu` (`alpha0` is not used); meant to be tried with mu = ρ.

`f` is evaluated every `check_every` iterations (and at the end), for logging, the best point and the optional
target `f_star`.

Returns `(x, history)`, `history` with one entry per check:
- if `f_star` is given and f(x) - f_star ≤ `primal_tol` at a check: that point,
- otherwise, by `return_point`: `:best_objective` (default) is the best checked point; `:random` is an iterate drawn
  with probability proportional to α_t, the output of the analysis of stochastic subgradient methods for weakly
  convex functions (Davis & Drusvyatskiy).

If `file_name` is given, one CSV row is written per check (plus row 0), with the columns of `projected_subgradient`.
"""
function projected_subgradient_stochastic(f, stoch_grad!, x0, project;
                                          alpha0=1.0,
                                          gscale=nothing,
                                          step_rule=:sqrt,                # or :adagrad, :strongly_convex
                                          mu=nothing,                     # modulus of :strongly_convex
                                          return_point=:best_objective,   # or :random
                                          f_star=nothing,
                                          primal_tol=1e-4,
                                          max_iter=typemax(Int),
                                          time_limit=Inf,
                                          check_every=100,
                                          seed=0,                         # for the random output iterate
                                          dist_to_solution=nothing,
                                          file_name=nothing,
                                          verbose=false,
                                          print_every=10_000)
    return_point in (:best_objective, :random) || throw(ArgumentError("return_point must be :best_objective or :random"))
    step_rule in (:sqrt, :adagrad, :strongly_convex) ||
        throw(ArgumentError("step_rule must be :sqrt, :adagrad or :strongly_convex"))
    step_rule == :strongly_convex && !(mu !== nothing && mu > 0) && throw(ArgumentError("mu > 0 is needed for :strongly_convex"))
    t_start = time()
    rng = StableRNG(seed)
    dist(x) = dist_to_solution === nothing ? NaN : dist_to_solution(x)
    gap(fx) = f_star === nothing ? NaN : fx - f_star

    x = project(Array{Float64}(x0))
    g = zeros(size(x))
    if step_rule == :sqrt
        if gscale === nothing
            stoch_grad!(g, x)
            gscale = norm(g)
        end
        gscale > 0 || throw(ArgumentError("gscale must be positive"))
    end
    gsum = 0.0                           # Σ ‖g_s‖² for :adagrad

    fx       = f(x)
    f_best   = fx
    x_best   = copy(x)
    x_random = copy(x)
    weight   = 0.0                       # sum of the step sizes so far
    reached  = f_star !== nothing && gap(fx) <= primal_tol
    history  = NamedTuple[]

    io = nothing
    if file_name !== nothing
        mkpath(dirname(file_name))
        io = open(file_name, "w")
        println(io, "iter,objective,primal_gap,step,step_size,dist_to_solution,time,best_objective")
    end
    function log_row(t, fx, step, alpha, x)
        io === nothing && return
        r6(v) = round(v; digits=6)
        println(io, join((t, r6(fx), r6(gap(fx)), r6(step), alpha, r6(dist(x)), r6(time() - t_start), r6(f_best)), ","))
        flush(io)
    end

    t = 0
    status = reached ? :primal_gap : :max_iter
    try
        log_row(0, fx, NaN, NaN, x)
        verbose && println("t=0  best f=$f_best  step=NaN")
        while !reached && t < max_iter
            if time() - t_start >= time_limit
                status = :time_limit
                break
            end
            stoch_grad!(g, x)
            t += 1
            if step_rule == :sqrt
                alpha = alpha0 / (gscale * sqrt(t))
            elseif step_rule == :adagrad
                gsum += sum(abs2, g)
                alpha = gsum > 0 ? alpha0 / sqrt(gsum) : 0.0
            else
                alpha = 1 / (mu * t)
            end

            # x is now the point that gets the weight α_t (the one the gradient was taken at)
            weight += alpha
            rand(rng) * weight < alpha && copyto!(x_random, x)

            x_new = project(x .- alpha .* g)
            step  = norm(x_new - x)
            x     = x_new

            if t % check_every == 0 || t == max_iter || time() - t_start >= time_limit
                fx = f(x)
                if fx < f_best
                    f_best = fx
                    x_best .= x
                end
                push!(history, (iter=t, objective=fx, gap=gap(fx), step=step, step_size=alpha, time=time() - t_start))
                log_row(t, fx, step, alpha, x)
                if f_star !== nothing && gap(fx) <= primal_tol
                    reached = true
                    status = :primal_gap
                end
            end
            verbose && t % print_every == 0 && println("t=$t  best f=$f_best  step=$step")
        end
    finally
        io === nothing || close(io)
    end

    verbose && println("stochastic PGD stopped: $status after $t iterations, best f=$f_best, $(round(time() - t_start; digits=2)) s")
    x_out = reached || return_point == :best_objective ? x_best : x_random
    return x_out, history
end
