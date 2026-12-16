# Stochastic (mini-batch) version of the proximal point method with the anytime schedule: the batch is redrawn at every
# subgradient call of the inner solver. Kept separate from ppa_routine.jl and asgari_strongly_convex.jl.
#
# Requirements on the oracle `stoch_grad!(storage, x)`: independent over calls, its expectation is a subgradient of f
# at x, and its norm is at most `G`. Then the subproblem bound E[H(x̄_T)] - min H ≤ 16 L² / (ρ (T+1)) holds in
# expectation. There is no certificate here, since it would need exact values of f and its subgradients.

"""
    asgari_stochastic(stoch_grad!, lmo, x0, mu, R, L, blocks; kwargs...)

The inner method of `asgari_strongly_convex` for a fixed number of blocks, without certificate, with a stochastic
subgradient oracle of the μ-strongly convex function (bounded by `L` on B(x0, R)). Returns `(x, stats)`, where `x`
is the weighted average of the LMO outputs (feasible), and `stats = (blocks, lmo_calls, timed_out)`.

`time_limit` is checked before every block and every `10 * check_every` LMO calls within a block; a block that runs out
of time is dropped, so `x` is the result of the completed blocks.

`callback(state)` is called every `check_every` blocks and after the last one, with `state = (iter, lmo_calls, x)`;
returning `true` stops the solver. `x` is a work array: do not modify or keep it.
"""
function asgari_stochastic(stoch_grad!, lmo, x0, mu, R, L, blocks;
                           check_every=100, time_limit=Inf, callback=nothing)
    t_start = time()
    z    = Array{Float64}(x0)
    sz   = size(z)
    Q    = zeros(sz)                 # dual variable, carried across blocks
    Qbar = zeros(sz)
    yt   = copy(z)
    gt   = zeros(sz)
    tmp  = zeros(sz)
    xblk = zeros(sz)
    xbar = copy(z)                   # feasible output before the first block
    lmo_calls = 0
    done      = 0
    timed_out = false

    for t in 1:blocks
        if time() - t_start >= time_limit
            timed_out = true
            break
        end
        bt = max(1, ceil(Int, (mu^2 * R^2 / L^2) * t))
        step = mu / bt
        fill!(Qbar, 0.0); fill!(xblk, 0.0)
        for r in 1:bt
            # a block can take far longer than the time budget: also check the time inside it
            if r % (10 * check_every) == 0 && time() - t_start >= time_limit
                timed_out = true
                break
            end
            Qbar .+= Q
            x = compute_extreme_point(lmo, -Q)
            lmo_calls += 1
            xblk .+= x
            @. tmp = Q + step * (yt - x)
            Q .= tmp .* min(1.0, L / norm(tmp))              # onto B(0, L)
        end
        timed_out && break                                   # the unfinished block is dropped
        Qbar ./= bt

        stoch_grad!(gt, yt)
        @. tmp = yt - 2 / (mu * (t + 1)) * (gt + Qbar)
        d = norm(tmp .- z)
        @. yt = z + (tmp - z) / max(1.0, d / R)              # onto B(z, R)

        @. xbar += 2 / (t + 1) * (xblk / bt - xbar)          # block t has weight t
        done = t

        if callback !== nothing && (t % check_every == 0 || t == blocks)
            callback((iter=t, lmo_calls=lmo_calls, x=xbar)) === true && break
        end
    end
    # report the unchecked blocks of an interrupted solve
    if callback !== nothing && timed_out && done > 0 && done % check_every != 0
        callback((iter=done, lmo_calls=lmo_calls, x=xbar))
    end
    return xbar, (blocks=done, lmo_calls=lmo_calls, timed_out=timed_out)
end

"""
    proximal_point_stochastic(f, stoch_grad!, x0, rho, lmo, R, G; kwargs...)

Proximal point method for a ρ-weakly convex f with the anytime schedule and a stochastic oracle. Stage k runs
`asgari_stochastic` for T_k = ⌈16 L² k / (μ G R)⌉ blocks on f(x) + ‖x - x_{k-1}‖² / (2λ_p), which is μ-strongly convex
with μ = 1/λ_p - ρ, and L = G + R/λ_p. `G` bounds the norm of the stochastic subgradients; R ≥ diam(X).

`lambda` ∈ (0, 2) sets the proximal parameter relative to the default: λ_p = lambda / (2ρ), so lambda = 1 is the
default λ_p = 1/(2ρ) with μ = ρ and L = G + 2ρR, and μ = ρ (2/lambda - 1) in general. It must stay below 2, where
λ_p = 1/ρ and the subproblem is only convex. A smaller lambda makes the subproblem more strongly convex but raises its
gradient bound L; the bound L²/μ is smallest at lambda = 2ρ / (2ρ + G/R). The guarantee below is for lambda = 1; for
other values the schedule only replaces ρ by μ (the same inner accuracy G R / k), which is not analysed.

`f` is the exact objective. It is used only at checks (every `check_every` blocks), for logging, the best point and
the optional target `f_star`; it does not enter the iterates.

Guarantee (in expectation): for a stage k drawn uniformly from (K/2, K], the center x_{k-1} satisfies
E‖∇φ_{1/(2ρ)}‖² ≤ 64 ρ G R / K.

Returns `(x, history)`:
- if `f_star` is given and the target is reached: the point reaching it,
- otherwise, by `return_point`: `:best_objective` (default) is the best point seen at a check (no guarantee);
  `:random_recent` is the random center of the guarantee above.

If `file_name` is given, one CSV row is written at every check (plus row 0 for x0). `step` is ‖x - x_{k-1}‖/λ_p with λ_p = lambda/(2ρ), the usual
estimate of the gradient of the Moreau envelope at the center x_{k-1}.
"""
function proximal_point_stochastic(f, stoch_grad!, x0, rho, lmo, R, G;
                                   lambda=1.0,                      # proximal parameter relative to 1/(2ρ): λ_p = lambda/(2ρ), 0 < lambda < 2
                                   return_point=:best_objective,    # or :random_recent
                                   f_star=nothing,                  # optional known optimal value
                                   primal_tol=1e-4,                 # stop if f(x) - f_star ≤ primal_tol
                                   inner_iters=0,                   # constant bound on number of inner iterations (blocks). 0 means computed bound
                                   max_iter=typemax(Int),           # maximum number of stages
                                   time_limit=Inf,
                                   check_every=100,
                                   check_stages=1,                  # with few blocks per stage: check only every check_stages-th stage end
                                   seed=0,                          # for the random output stage
                                   dist_to_solution=nothing,
                                   file_name=nothing,
                                   verbose=false)
    rho > 0 && G > 0 || throw(ArgumentError("rho and G must be positive"))
    return_point in (:best_objective, :random_recent) ||
        throw(ArgumentError("return_point must be :best_objective or :random_recent"))
    t_start  = time()
    deadline = t_start + time_limit
    rng = StableRNG(seed)
    0 < lambda < 2 || throw(ArgumentError("lambda must lie in (0, 2): the proximal parameter lambda/(2 rho) must stay below 1/rho"))
    inv_lambda = 2 * rho / lambda        # 1/λ_p
    mu = inv_lambda - rho                # strong convexity modulus of the subproblems (exactly ρ for lambda = 1)
    L = G + R * inv_lambda

    gap(fx) = f_star === nothing ? NaN : fx - f_star
    dist(x) = dist_to_solution === nothing ? NaN : dist_to_solution(x)

    xk      = Array{Float64}(x0)
    f_best  = f(xk)
    x_fbest = copy(xk)
    reached = f_star !== nothing && gap(f_best) <= primal_tol
    # Uniform sample from the centers of the stages in (k/2, k], storing only a few of them: each stage gets a random
    # priority and the smallest priority in the window is taken (a sliding-window minimum).
    window = Tuple{Int,Float64,Matrix{Float64}}[]
    stage_blocks = Ref(0)                                        # blocks of the running stage, for check_stages

    history     = NamedTuple[]
    k           = 0
    total_inner = 0
    total_lmo   = 0

    io = nothing
    if file_name !== nothing
        mkpath(dirname(file_name))
        io = open(file_name, "w")
        println(io, "outer,primal_gap,step,inner_iters_total,lmo_calls_total,dist_to_solution,time,inner_iter,objective,best_objective")
    end
    function log_row(k, fx, step, x, iter=0, lmo_calls=0)
        io === nothing && return
        r6(v) = round(v; digits=6)
        println(io, join((k, r6(gap(fx)), r6(step), total_inner + iter, total_lmo + lmo_calls, r6(dist(x)),
                          r6(time() - t_start), iter, r6(fx), r6(f_best)), ","))
        flush(io)
    end

    status = :max_iter
    try
        log_row(0, f_best, NaN, xk)
        verbose && println("stage 0: blocks=0  step=NaN  f=$f_best  best=$f_best")
        while k < max_iter
            if reached
                status = :primal_gap
                break
            end
            remaining = deadline - time()
            if remaining <= 0
                status = :time_limit
                break
            end

            xc = copy(xk)                                        # prox center
            function prox_grad!(storage, z)
                stoch_grad!(storage, z)
                storage .+= inv_lambda .* (z .- xc)
                return storage
            end
            fx, x_reached = NaN, nothing
            function check(state)
                # a check at the end of a short stage (fewer than check_every blocks) is skipped unless it is the
                # check_stages-th stage: evaluating f would otherwise cost more than the stage itself
                if check_stages > 1 && state.iter == stage_blocks[] && state.iter % check_every != 0 && (k + 1) % check_stages != 0
                    return false
                end
                fx = f(state.x)
                if fx < f_best
                    f_best = fx
                    x_fbest .= state.x
                end
                log_row(k + 1, fx, norm(state.x - xc) * inv_lambda, state.x, state.iter, state.lmo_calls)
                if f_star !== nothing && gap(fx) <= primal_tol
                    x_reached = copy(state.x)
                    return true
                end
                return false
            end

            bound = 16 * L^2 * (k + 1) / (mu * G * R)
            blocks = ceil(Int, inner_iters == 0 ? bound : min(inner_iters, bound))
            stage_blocks[] = blocks
            xk, stats = asgari_stochastic(prox_grad!, lmo, xc, mu, R, L, blocks;
                                          check_every=check_every, time_limit=remaining, callback=check)
            k += 1
            total_inner += stats.blocks
            total_lmo   += stats.lmo_calls
            step = norm(xk - xc) * inv_lambda                    # ‖x - x_c‖/λ_p ≈ gradient of the Moreau envelope

            if !stats.timed_out && x_reached === nothing         # only completed stages enter the output rule
                priority = rand(rng)
                while !isempty(window) && window[end][2] >= priority
                    pop!(window)
                end
                push!(window, (k, priority, xc))
                while window[1][1] <= k ÷ 2
                    popfirst!(window)
                end
            end

            push!(history, (outer=k, step=step, inner_iters=stats.blocks, inner_iters_total=total_inner,
                            lmo_calls_total=total_lmo, objective=fx, best_objective=f_best, gap=gap(fx),
                            time=time() - t_start))
            verbose && println("stage $k: blocks=$(stats.blocks)  step=$step  f=$fx  best=$f_best")

            if x_reached !== nothing
                reached = true
                x_fbest .= x_reached
            end
        end
        reached && (status = :primal_gap)
    finally
        io === nothing || close(io)
    end

    verbose && println("stochastic PPA stopped: $status after $k stages, $(round(time() - t_start; digits=2)) s")
    x_out = reached || return_point == :best_objective || isempty(window) ? x_fbest : window[1][3]
    return x_out, history
end
