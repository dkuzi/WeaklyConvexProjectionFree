"""
    projected_subgradient(f, grad_f!, x0, project; kwargs...)

Projected subgradient method over the closed convex set given by `project`:

    x_{t+1} = project(x_t - α_t g_t),   g_t a subgradient of f at x_t.

`grad_f!(storage, x)` writes a subgradient into `storage`; `project(y)` returns the Euclidean (Frobenius)
projection of `y` onto the feasible set. It may modify and return `y`. `x0` is projected before the start.
If `radius` is given, the projection is called as `project(y, radius)` instead, so that e.g.
`project_nuclear_ball` or `project_l2_ball` can be passed directly.

Step sizes α_t:
- `stepsize = (t, gap, gnorm) -> α` if given (`gap` is NaN without `f_star`),
- otherwise the Polyak step (f(x_t) - f_star) / ‖g_t‖² if `f_star` is given,
- otherwise `alpha0 / (‖g_t‖ √t)`, i.e. the step has length `alpha0 / √t` before projection.

Stops when f(x) - f_star ≤ `primal_tol` (only with `f_star`), when g_t = 0, after `max_iter` iterations
or after `time_limit` seconds.

Returns `(x, history)` with `x` the iterate with the smallest objective value.
If `file_name` (full path) is given, one CSV row is written per iteration (plus row 0 for x0). For cheap
iterations, `log_every = k > 1` keeps (in the CSV and in `history`) only the first 100 iterations, every k-th one
and the last one; the column `best_objective` still accounts for all iterations.
"""
function projected_subgradient(f, grad_f!, x0, project;
                               radius=nothing,             # if given, project(y, radius) is called
                               f_star=nothing,             # known optimal value
                               primal_tol=1e-4,            # stop if f(x) - f_star ≤ primal_tol (only with f_star)
                               stepsize=nothing,           # (t, gap, gnorm) -> α
                               alpha0=1.0,                 # length of the first step of the default rule without f_star
                               max_iter=10_000,
                               time_limit=Inf,             # wall-clock limit in seconds
                               dist_to_solution=nothing,   # x -> distance of x to the solution set (logging only)
                               file_name=nothing,          # full path of the CSV log file
                               log_every=1,                # after iteration 100, log every k-th iteration only
                               verbose=false,
                               print_every=100)
    t_start = time()
    proj(y) = radius === nothing ? project(y) : project(y, radius)
    dist(x) = dist_to_solution === nothing ? NaN : dist_to_solution(x)
    gap(fx) = f_star === nothing ? NaN : fx - f_star

    x      = proj(Array{Float64}(x0))       # dense copy, made feasible
    g      = zeros(size(x))
    fx     = f(x)
    x_best = copy(x)
    f_best = fx

    history = NamedTuple[]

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
        flush(io)                              # keep partial results if the job is killed
    end

    t = 0
    status = :max_iter
    logged = 0                                 # last iteration that was logged
    step, alpha = NaN, NaN
    function record()
        push!(history, (iter=t, objective=fx, gap=gap(fx), step=step, step_size=alpha, time=time() - t_start))
        log_row(t, fx, step, alpha, x)
        logged = t
    end
    try
        log_row(0, fx, NaN, NaN, x)
        verbose && println("t=0  f=$fx  gap=$(gap(fx))  step=NaN")
        while true
            if f_star !== nothing && gap(fx) <= primal_tol
                status = :primal_gap
                break
            end
            t >= max_iter && break
            if time() - t_start >= time_limit
                status = :time_limit
                break
            end

            grad_f!(g, x)
            gnorm = norm(g)
            if gnorm == 0
                status = :zero_subgradient
                break
            end
            t += 1
            alpha = stepsize !== nothing ? stepsize(t, gap(fx), gnorm) :
                    f_star   !== nothing ? gap(fx) / gnorm^2 :
                                           alpha0 / (gnorm * sqrt(t))

            x_new = proj(x .- alpha .* g)
            step  = norm(x_new - x)
            x     = x_new
            fx    = f(x)
            if fx < f_best
                f_best = fx
                x_best .= x
            end

            (t <= 100 || t % log_every == 0) && record()
            verbose && t % print_every == 0 && println("t=$t  f=$fx  gap=$(gap(fx))  step=$step")
        end
        logged < t && record()
    finally
        io === nothing || close(io)
    end

    verbose && println("projected subgradient stopped: $status after $t iterations, best f=$f_best, $(round(time() - t_start; digits=2)) s")
    return x_best, history
end


# ---------------------------------------------------------------------------------------------------
# Projections. Use e.g. `projected_subgradient(f, grad_f!, x0, project_nuclear_ball; radius=tau)`.

"""
    project_l2_ball(x, radius)

Projection onto {‖x‖ ≤ radius} (Euclidean norm for vectors, Frobenius norm for matrices).
"""
function project_l2_ball(x, radius)
    nx = norm(x)
    return nx <= radius ? x : x .* (radius / nx)
end

"""
    project_simplex(v, radius)

Projection of the vector `v` onto {w ≥ 0, Σ w = radius}, radius > 0.
"""
function project_simplex(v, radius)
    u = sort(v; rev=true)
    c = cumsum(u)
    k = findlast(i -> u[i] * i > c[i] - radius, eachindex(u))
    theta = (c[k] - radius) / k
    return max.(v .- theta, 0.0)
end

"""
    project_nuclear_ball(X, radius)

Projection onto {‖X‖* ≤ radius}: project the singular values onto the ℓ1 ball. Needs a thin SVD per call.
"""
function project_nuclear_ball(X, radius)
    F = svd(X)
    sum(F.S) <= radius && return X
    s = project_simplex(F.S, radius)
    r = count(>(0), s)
    return (F.U[:, 1:r] .* s[1:r]') * F.Vt[1:r, :]
end

"""
    project_birkhoff(Y; tol=1e-8, maxiter=100_000)

Projection (Frobenius) onto the Birkhoff polytope {P ≥ 0, P1 = 1, Pᵀ1 = 1} by Dykstra's algorithm, alternating
between the affine set {P1 = 1, Pᵀ1 = 1} (closed form) and the nonnegative orthant. Only the orthant needs
a Dykstra correction term, since the other set is affine.

Stops when both iterates agree and the correction has settled, up to `tol` (Frobenius norm); warns if this
is not reached within `maxiter` iterations. The result is exactly nonnegative; row and column sums are 1
up to about `tol`.
"""
function project_birkhoff(Y; tol=1e-8, maxiter=100_000)
    n = size(Y, 1)
    size(Y, 2) == n || throw(DimensionMismatch("Y must be square"))
    X = Array{Float64}(Y)                 # current nonnegative iterate
    Z = similar(X)                        # current iterate with unit row and column sums
    Q = zeros(n, n)                       # Dykstra correction of the orthant
    for _ in 1:maxiter
        r = vec(sum(X; dims=2)) .- 1
        c = vec(sum(X; dims=1)) .- 1
        shift = sum(r) / n^2
        Z .= X .- r ./ n .- c' ./ n .+ shift
        change = 0.0
        gap = 0.0
        @inbounds for i in eachindex(X)
            v = Z[i] + Q[i]
            x = max(v, 0.0)
            q = v - x
            change += abs2(q - Q[i])
            gap += abs2(x - Z[i])
            X[i] = x
            Q[i] = q
        end
        sqrt(change) <= tol && sqrt(gap) <= tol && return X
    end
    @warn "project_birkhoff: tolerance not reached" tol maxiter maxlog = 5
    return X
end
