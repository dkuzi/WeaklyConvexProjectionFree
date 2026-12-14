"""
    proximal_point(f, grad_f!, x0, rho, lmo, R, G; kwargs...)

Inexact proximal point algorithm (IPPA) for a ρ-weakly convex function f over the feasible set of `lmo`:

    x_{t+1} ← σ-minimizer of  x ↦ f(x) + ‖x - x_t‖² / (2λ),   σ = λ ε² / (8 (1 + 1/(λμ))),  μ = 1/λ - ρ,

where each prox subproblem (μ-strongly convex) is solved by `asgari_strongly_convex` to accuracy σ.

`schedule` sets how accurately each subproblem is solved:
- `:fixed` (default): to the accuracy σ given by `epsilon`; the certificate ends the inner solve as soon as it is reached.
- `:anytime`: no target accuracy. Stage k runs exactly T_k = ⌈16 L² k / (ρ G R)⌉ blocks, L = G + 2ρR, which gives a
  subproblem gap of at most GR/k; the certificate does not end a stage. `epsilon` is not used and the step criterion
  is off unless `min_step_tol` is given. Requires `lambda = 1/(2ρ)`, diam(X) ≤ R and G > 0. After K completed stages
  the output rule of `:algorithm3` picks a center with ‖∇φ_λ‖² ≤ 64 ρ G R / K, where the squared bound of stage k is
  8 ρ² ‖x_k - x_{k-1}‖² + 16 ρ G R / k.

Stopping criteria (whichever comes first):
- if `f_star` is given:  f(x_{t+1}) - f_star ≤ `primal_tol`;  otherwise:  ‖x_{t+1} - x_t‖ ≤ `min_step_tol`,
- if `stationarity_tol` is given: the certified stationarity bound (below) is ≤ `stationarity_tol`. It is checked at
  every stopping check of the inner solver. The step criterion is then off unless `min_step_tol` is given too,
- `max_iter` outer iterations (T in the algorithm),
- `time_limit` seconds of wall-clock time (the remaining time is passed on to the inner solver).

Stationarity bound: with x* the exact prox point of the center x_t, ‖x_t - x*‖ / λ is the gradient norm of the
Moreau envelope at x_t. With F the μ-strongly convex subproblem, F(x_t) = f(x_t), and the inner solver's bounds
lb ≤ F(x*), ub = F(x̃),

    ‖x_t - x*‖ ≤ min( √(2 (f(x_t) - lb) / μ),  ‖x̃ - x_t‖ + √(2 (ub - lb) / μ) ).

The bound divided by λ certifies the center x_t (not x̃). It requires `rho` to be a valid weak-convexity modulus.

Returns `(x, history)`:
- with `f_star`: the iterate with the smallest primal gap (the one meeting `primal_tol`, if reached),
- if stopped by `stationarity_tol`: the certified center x_t,
- otherwise, by `return_point`: `:best_objective` (default) is the point with the smallest objective value seen at any
  stopping check; `:algorithm3` is the output of the underlying analysis: x_t̂ with t̂ ∈ argmin_t ‖x_{t+1} - x_t‖, or,
  for `schedule=:anytime`, the center with the smallest bound above (completed stages only; history field `anytime_bound`
  is its square root).

If `file_name` (full path) is given, one CSV row is written at every stopping check of the inner solver, i.e. every
`inner_check_every` inner iterations and at the end of each inner solve (plus row 0 for x0). The row describes the
point the inner solver would return if it stopped there; `inner_iters_total` and the LMO counts are cumulative.
`objective` is f at that point, `best_objective` the smallest value so far, and `stationarity_bound` the certified
bound for the current prox center.
"""
function proximal_point(f, grad_f!, x0, rho, lmo, R, G;
                        lambda=1 / (2 * rho),       # prox parameter, λ ∈ (0, 1/ρ)
                        epsilon=1e-2,               # target accuracy ε, sets the inner accuracy σ
                        f_star=nothing,             # known optimal value; if given, the primal gap is the stopping criterion
                        primal_tol=1e-4,            # stop if f(x) - f_star ≤ primal_tol   (only with f_star)
                        schedule=:anytime,          # or :anytime, see above
                        stationarity_tol=nothing,   # stop if the certified stationarity bound is ≤ this value
                        min_step_tol=stationarity_tol === nothing && schedule == :fixed ? 1e-4 : -Inf,
                                                    # stop if ‖x_{t+1} - x_t‖ ≤ min_step_tol (only without f_star)
                        return_point=:best_objective,   # or :algorithm3 (only without f_star)
                        max_iter=typemax(Int),      # maximum number of outer iterations T
                        time_limit=Inf,             # wall-clock limit in seconds
                        inner_check_every=100,
                        dist_to_solution=nothing,   # x -> distance of x to the solution set (logging only)
                        file_name=nothing,          # full path of the CSV log file
                        verbose=false)
    0 < lambda < 1 / rho || throw(ArgumentError("lambda must lie in (0, 1/rho)"))
    return_point in (:best_objective, :algorithm3) ||
        throw(ArgumentError("return_point must be :best_objective or :algorithm3"))
    schedule in (:fixed, :anytime) || throw(ArgumentError("schedule must be :fixed or :anytime"))
    anytime = schedule == :anytime
    anytime && !(lambda ≈ 1 / (2 * rho) && G > 0) &&
        throw(ArgumentError("schedule=:anytime requires lambda = 1/(2 rho) and G > 0"))
    t_start  = time()
    deadline = t_start + time_limit

    mu    = 1 / lambda - rho                               # strong convexity of the prox subproblem
    sigma = lambda * epsilon^2 / (8 * (1 + 1 / (lambda * mu)))   # inner accuracy
    L     = G + R / lambda                                 # subproblem Lipschitz constant on B(x_t, R)

    use_gap = f_star !== nothing
    gap(x)  = use_gap ? f(x) - f_star : NaN
    dist(x) = dist_to_solution === nothing ? NaN : dist_to_solution(x)

    xk        = Array{Float64}(x0)                        # dense copy (x0 may be e.g. a RankOneMatrix)
    g         = gap(xk)
    x_hat     = copy(xk)                                   # x_t̂, t̂ ∈ argmin_t ‖x_{t+1} - x_t‖
    best_step = Inf                                        # smallest step, or smallest squared anytime bound
    x_best    = copy(xk)                                   # iterate with the smallest primal gap (only with f_star)
    best_gap  = g

    f_best      = f(xk)                                    # smallest objective seen at any stopping check
    x_fbest     = copy(xk)
    x_certified = nothing                                  # prox center meeting stationarity_tol

    history     = NamedTuple[]
    t           = 0
    total_inner = 0                            # cumulative inner iterations
    total_lmo   = 0                            # cumulative LMO calls (dual block + certificate)
    total_cert  = 0                            # cumulative LMO calls made by the certificate only

    # CSV log: one row per stopping check of the inner solver, plus row 0 for x0
    io = nothing
    if file_name !== nothing
        mkpath(dirname(file_name))
        io = open(file_name, "w")
        println(io, "outer,primal_gap,step,inner_iters_total,lmo_calls_total,cert_lmo_calls_total,dist_to_solution,time,inner_iter,inner_lb,inner_ub,inner_gap,objective,best_objective,stationarity_bound")
    end
    # `state` is the inner solver's state at a stopping check; the totals only contain finished inner solves
    function log_row(t, g, step, x, fx, bound, state=(iter=0, lmo_calls=0, cert_lmo_calls=0, lb=NaN, ub=NaN))
        io === nothing && return
        r6(v) = round(v; digits=6)
        println(io, join((t, r6(g), r6(step), total_inner + state.iter, total_lmo + state.lmo_calls,
                          total_cert + state.cert_lmo_calls, r6(dist(x)), r6(time() - t_start),
                          state.iter, r6(state.lb), r6(state.ub), r6(state.ub - state.lb), r6(fx), r6(f_best), r6(bound)), ","))
        flush(io)                              # keep partial results if the job is killed
    end

    if verbose
        accuracy = anytime ? "anytime schedule, T_k=$(ceil(Int, 16 * L^2 / (rho * G * R)))k" : "sigma=$sigma"
        println("IPPA: lambda=$lambda  mu=$mu  $accuracy  stopping on $(use_gap ? "primal gap" : anytime ? "budget" : "step length")")
    end
    status = :max_iter
    try
        log_row(0, g, NaN, xk, f_best, NaN)
        verbose && println("t=0  step=NaN  f=$f_best  gap=$g  stationarity≤NaN  inner_iters=0")
        while t < max_iter
            if use_gap && g <= primal_tol
                status = :primal_gap
                break
            end
            remaining = deadline - time()
            if remaining <= 0
                status = :time_limit
                break
            end

            xc = copy(xk)                                    # freeze prox center for the closures
            prox_func(z) = f(z) + norm(z - xc)^2 / (2 * lambda)
            function prox_grad!(storage, z)
                grad_f!(storage, z)
                storage .+= (z .- xc) ./ lambda
                return storage
            end
            fc = f(xc)
            fx, bound = fc, NaN                              # objective and stationarity bound at the latest check
            function check(state)
                dist_center = norm(state.x - xc)
                fx = state.ub - dist_center^2 / (2 * lambda)         # f(x̃), without another evaluation of f
                if fx < f_best
                    f_best = fx
                    x_fbest .= state.x
                end
                bound = min(sqrt(2 * max(fc - state.lb, 0.0) / mu),
                            dist_center + sqrt(2 * max(state.ub - state.lb, 0.0) / mu)) / lambda
                log_row(t + 1, use_gap ? fx - f_star : NaN, dist_center, state.x, fx, bound, state)
                if stationarity_tol !== nothing && bound <= stationarity_tol
                    x_certified = xc
                    return true                                  # stop the inner solver
                end
                return false
            end
            # anytime: exactly T_k blocks; tol = -Inf keeps the certificate from ending the stage early
            blocks = anytime ? ceil(Int, 16 * L^2 * (t + 1) / (rho * G * R)) : 0      # 0: derived from sigma
            xk, stats = asgari_strongly_convex(prox_func, prox_grad!, lmo, xc, mu, R, L;
                                               maxiter=blocks, tol=anytime ? -Inf : sigma,
                                               check_every=inner_check_every, time_limit=remaining, callback=check)
            t += 1
            step = norm(xk - xc)
            # an interrupted anytime stage has no accuracy guarantee and does not enter the output rule
            score = !anytime ? step : stats.timed_out ? Inf : 8 * rho^2 * step^2 + 16 * rho * G * R / t
            if score < best_step
                best_step = score
                x_hat .= xc                                  # Algorithm 3 returns x_t̂, the prox center
            end
            g = gap(xk)
            if use_gap && g < best_gap
                best_gap = g
                x_best  .= xk
            end
            total_inner += stats.iters
            total_lmo   += stats.lmo_calls
            total_cert  += stats.cert_lmo_calls
            push!(history, (outer=t, gap=g, step=step, inner_iters=stats.iters, inner_gap=stats.gap,
                            inner_iters_total=total_inner, lmo_calls_total=total_lmo,
                            cert_lmo_calls_total=total_cert, time=time() - t_start,
                            objective=fx, best_objective=f_best, stationarity_bound=bound,
                            anytime_bound=anytime && !stats.timed_out ? sqrt(score) : NaN))
            verbose && println("t=$t  step=$step  f=$fx  gap=$g  stationarity≤$bound  inner_iters=$(stats.iters)")

            if x_certified !== nothing
                status = :stationarity
                break
            end

            if !use_gap && step <= min_step_tol
                status = :min_step
                break
            end
        end
        # the gap can be reached on the very last allowed iteration
        use_gap && g <= primal_tol && (status = :primal_gap)
    finally
        io === nothing || close(io)
    end

    verbose && println("IPPA stopped: $status after $t outer iterations, $(round(time() - t_start; digits=2)) s")
    x_out = use_gap ? x_best :
            x_certified !== nothing ? x_certified :
            return_point == :algorithm3 ? x_hat : x_fbest
    return x_out, history
end


"""
    proximal_point_staged(f, grad_f!, x0, rho, lmo, R, G; f_star, kwargs...)

Proximal point algorithm with staged accuracy targets. To avoid unnecessarily accurate and long inner solves in the early stages,
we make use of the convergence guarantee of inexact PPA being agnostic of the specific choice of the starting point x0. Thus, we stage
the solving process by gradually decreasing the target gap ε_p (by the factor `shrink`) until we reach `primal_tol`. By warm-starting
the inner solver, we keep the progress of the previous stages while maintaining lower computational cost for early stages.
The final stage is solved to the desired accuracy.

Stage j uses inner accuracy δ = ε_p / (4 (1 + 1/(λμ))) and a budget of K = ⌈4 Δ / ε_p⌉ outer iterations, Δ the current gap.
This requires the optimal value, so `f_star` is mandatory.

Stops when f(x) - f_star ≤ `primal_tol`, after the final stage's budget, after `max_iter` outer iterations, or after
`time_limit` seconds (the remaining time is passed on to the inner solver).

Returns `(x, history)` with `x` the iterate with the smallest primal gap.
If `file_name` (full path) is given, one CSV row is written at every stopping check of the inner solver, i.e. every
`inner_check_every` inner iterations and at the end of each inner solve (plus row 0 for x0). The row describes the
point the inner solver would return if it stopped there; `inner_iters_total` and the LMO counts are cumulative.
`objective` is f at that point, `best_objective` the smallest value so far, and `stationarity_bound` the certified
Moreau-envelope gradient bound for the current prox center (see `proximal_point`).
"""
function proximal_point_staged(f, grad_f!, x0, rho, lmo, R, G;
                               f_star,                     # known optimal value (required)
                               lambda=1 / (2 * rho),       # prox parameter, λ ∈ (0, 1/ρ)
                               primal_tol=1e-4,            # final primal-gap target
                               eps_p0=nothing,             # first-stage target (default: shrink * initial gap)
                               shrink=0.5,                 # ε_p multiplier per stage
                               max_iter=typemax(Int),      # maximum total number of outer iterations
                               time_limit=Inf,             # wall-clock limit in seconds
                               inner_check_every=100,
                               dist_to_solution=nothing,   # x -> distance of x to the solution set (logging only)
                               file_name=nothing,          # full path of the CSV log file
                               verbose=false)
    0 < lambda < 1 / rho || throw(ArgumentError("lambda must lie in (0, 1/rho)"))
    t_start  = time()
    deadline = t_start + time_limit

    mu = 1 / lambda - rho                      # strong convexity of the prox subproblem
    L  = G + R / lambda                        # subproblem Lipschitz constant on B(x_t, R)
    c  = 4 * (1 + 1 / (lambda * mu))           # δ = ε_p / c

    gap(x)  = f(x) - f_star
    dist(x) = dist_to_solution === nothing ? NaN : dist_to_solution(x)

    xk       = Array{Float64}(x0)                         # dense copy (x0 may be e.g. a RankOneMatrix)
    g        = gap(xk)
    x_best   = copy(xk)                        # iterate with the smallest primal gap
    best_gap = g
    eps_p    = max(eps_p0 === nothing ? shrink * g : eps_p0, primal_tol)

    f_best      = g + f_star                   # smallest objective seen at any stopping check

    history     = NamedTuple[]
    total       = 0
    stage       = 0
    total_inner = 0                            # cumulative inner iterations
    total_lmo   = 0                            # cumulative LMO calls (dual block + certificate)
    total_cert  = 0                            # cumulative LMO calls made by the certificate only

    # CSV log: one row per stopping check of the inner solver, plus row 0 for x0
    io = nothing
    if file_name !== nothing
        mkpath(dirname(file_name))
        io = open(file_name, "w")
        println(io, "stage,outer,eps_p,primal_gap,step,inner_iters_total,lmo_calls_total,cert_lmo_calls_total,dist_to_solution,time,inner_iter,inner_lb,inner_ub,inner_gap,objective,best_objective,stationarity_bound")
    end
    # `state` is the inner solver's state at a stopping check; the totals only contain finished inner solves
    function log_row(stage, outer, eps_p, g, step, x, fx, bound,
                     state=(iter=0, lmo_calls=0, cert_lmo_calls=0, lb=NaN, ub=NaN))
        io === nothing && return
        r6(v) = round(v; digits=6)
        println(io, join((stage, outer, r6(eps_p), r6(g), r6(step), total_inner + state.iter,
                          total_lmo + state.lmo_calls, total_cert + state.cert_lmo_calls,
                          r6(dist(x)), r6(time() - t_start),
                          state.iter, r6(state.lb), r6(state.ub), r6(state.ub - state.lb), r6(fx), r6(f_best), r6(bound)), ","))
        flush(io)                              # keep partial results if the job is killed
    end

    status = :final_stage
    try
        log_row(0, 0, eps_p, g, NaN, xk, f_best, NaN)
        verbose && println("t=0  step=NaN  f=$f_best  gap=$g  inner_iters=0")
        while true
            stage += 1
            delta = eps_p / c                                    # inner accuracy for this stage
            K     = max(1, ceil(Int, 4 * max(g, 0.0) / eps_p))   # = 8Δ/(λ ε_j²) with Δ = current gap
            verbose && println("stage $stage: eps_p=$eps_p  delta=$delta  budget=$K  gap=$g")

            k = 0
            while k < K && g > eps_p
                if total >= max_iter
                    status = :max_iter
                    break
                end
                remaining = deadline - time()
                if remaining <= 0
                    status = :time_limit
                    break
                end

                xc = copy(xk)                                    # freeze prox center for the closures
                prox_func(z) = f(z) + norm(z - xc)^2 / (2 * lambda)
                function prox_grad!(storage, z)
                    grad_f!(storage, z)
                    storage .+= (z .- xc) ./ lambda
                    return storage
                end
                fc = g + f_star                                  # f(xc)
                fx, bound = fc, NaN
                function check(state)
                    dist_center = norm(state.x - xc)
                    fx = state.ub - dist_center^2 / (2 * lambda)     # f(x̃), without another evaluation of f
                    f_best = min(f_best, fx)
                    bound = min(sqrt(2 * max(fc - state.lb, 0.0) / mu),
                                dist_center + sqrt(2 * max(state.ub - state.lb, 0.0) / mu)) / lambda
                    log_row(stage, total + 1, eps_p, fx - f_star, dist_center, state.x, fx, bound, state)
                    return false
                end
                xk, stats = asgari_strongly_convex(prox_func, prox_grad!, lmo, xc, mu, R, L;
                                                   tol=delta, check_every=inner_check_every,
                                                   time_limit=remaining, callback=check)
                k += 1; total += 1
                step = norm(xk - xc)
                g = gap(xk)
                if g < best_gap
                    best_gap = g
                    x_best  .= xk
                end
                total_inner += stats.iters
                total_lmo   += stats.lmo_calls
                total_cert  += stats.cert_lmo_calls
                push!(history, (stage=stage, outer=total, eps_p=eps_p, gap=g, step=step,
                                inner_iters=stats.iters, inner_gap=stats.gap,
                                inner_iters_total=total_inner, lmo_calls_total=total_lmo,
                                cert_lmo_calls_total=total_cert, time=time() - t_start,
                                objective=fx, best_objective=f_best, stationarity_bound=bound))
                                verbose && println("t=$total  step=$step  f=$fx  gap=$g  inner_iters=$(stats.iters)")
            end

            # done: final target reached, final stage's budget spent, or iteration / time cap hit
            if g <= primal_tol
                status = :primal_gap
                break
            end
            (status in (:max_iter, :time_limit) || eps_p <= primal_tol) && break
            eps_p = max(shrink * eps_p, primal_tol)              # next stage (warm start: xk carries over)
        end
    finally
        io === nothing || close(io)
    end

    verbose && println("staged PPA stopped: $status after $total outer iterations ($stage stages), $(round(time() - t_start; digits=2)) s")
    return x_best, history
end
