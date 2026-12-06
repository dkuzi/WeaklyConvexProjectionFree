"""
    This function implements the adapted algorithm of Asgari & Neely to the strongly convex setting as proposed in [add link to thesis here].
    We keep track of a best lower bound and terminate the solving process when the gap between our current best value and the best lower bound reaches the desired tolerance.
    This may not always be the true gap to the optimal value but the certificate does not need to know the optimal solution to provide a valid lower bound.

    Works for any array shape of `x0` (vectors, matrices, ...): all work arrays take the shape of `x0`, `norm` and `dot`
    are the Euclidean / Frobenius ones, and `lmo` receives directions of that same shape.

    `time_limit` (seconds) is checked at the start of every iteration. If it is reached, the iterates computed so far
    are evaluated once more (unless the last iteration already was) and the best point found is returned,
    with `timed_out = true` in the returned stats.

    `callback(state)` (optional) is called after every evaluation of the stopping check, including the final one
    after a time-out, with `state = (iter, lmo_calls, cert_lmo_calls, lb, ub, x)`: the counters so far, the best
    lower / upper bound and the point `x` attaining `ub`. `x` is a work array: do not modify or keep it.
    If the callback returns `true` at a regular check, the solver stops there.
"""
function asgari_strongly_convex(f, grad!, lmo, x0, mu, R, G;
                                maxiter=0, tol=1e-2, check_every=1, verbose=false,
                                time_limit=Inf,   # wall-clock limit in seconds, checked at the start of each iteration
                callback=nothing) # called at every stopping check, see above
    t_start = time()
    if maxiter == 0 && tol > 0
        maxiter = ceil(Int, 16 * G^2 / (mu * tol))
    elseif maxiter > 0 && tol == 0
        tol = 16 * G^2 / (mu * (maxiter + 1))
    end
    z  = Array{Float64}(x0)      # ball center, z ∈ X (dense copy: x0 may be e.g. a FrankWolfe.RankOneMatrix)
    sz = size(z)                 # vector or matrix shape, used for all work arrays

    Q    = zeros(sz)             # Q_{t,1}, carried across blocks
    Qbar = zeros(sz)
    yt   = copy(z)
    gt   = zeros(sz)
    tmp  = zeros(sz)
    a    = zeros(sz)

    # accumulators (unnormalized weight t)
    W     = 0.0
    x_sum = zeros(sz)            # Σ_t (t/b_t) Σ_r x_{t,r}  (total weight W)
    a_sum = zeros(sz)            # Σ_t t (a_t - z)
    k_sum = 0.0                  # Σ_t t (f(y_t) - |g_t|²/(2μ) + μ/2 |a_t - z|²)
    Q_sum = zeros(sz)            # Σ_t t Q̄_t

    best_lb, best_ub = -Inf, Inf
    best_x = copy(z)
    lmo_calls      = 0           # all LMO calls (dual block + certificate)
    cert_lmo_calls = 0           # LMO calls made by the certificate only
    timed_out      = false
    last_checked   = 0           # last iteration at which the stopping check was evaluated
    t = 1
    while t <= maxiter
        # ---- time limit ----
        if time() - t_start >= time_limit
            timed_out = true
            break
        end

        # ---- dual block ----
        bt = ceil(Int, (mu^2 * R^2 / G^2) * t)
        step = mu / bt
        fill!(Qbar, 0.0)
        for r in 1:bt
            Qbar .+= Q                               # Q_{t,r}, before update
            x = compute_extreme_point(lmo, -Q)       # argmax_x <Q, x>
            lmo_calls += 1
            x_sum .+= (t / bt) .* x
            @. tmp = Q + step * (yt - x)
            Q .= tmp .* min(1.0, G / norm(tmp))      # proj onto B(0, G)
        end
        Qbar ./= bt

        # ---- oracle at y_t ----
        grad!(gt, yt)
        fy = f(yt)

        # ---- certificate accumulators ----
        @. a = yt - gt / mu - z
        W     += t
        a_sum .+= t .* a
        k_sum += t * (fy - dot(gt, gt) / (2mu) + mu / 2 * dot(a, a))
        Q_sum .+= t .* Qbar

        # ---- stopping check ----
        if t % check_every == 0 || t == maxiter
            lb = certificate_lower_bound(lmo, z, R, mu, W, a_sum, k_sum, Q_sum)   # 1 LMO call
            lmo_calls += 1
            cert_lmo_calls += 1
            last_checked = t
            xbar = x_sum ./ W
            ub = f(xbar)
            best_lb = max(best_lb, lb)
            if ub < best_ub
                best_ub = ub
                best_x .= xbar
            end
            verbose && println("t=$t  ub=$best_ub  lb=$best_lb  gap=$(best_ub - best_lb)")
            stop = callback === nothing ? false :
                   callback((iter=t, lmo_calls=lmo_calls, cert_lmo_calls=cert_lmo_calls,
                             lb=best_lb, ub=best_ub, x=best_x))
            (best_ub - best_lb <= tol || stop === true) && break
        end

        # ---- primal step ----
        @. tmp = yt - 2 / (mu * (t + 1)) * (gt + Qbar)
        d = norm(tmp .- z)
        @. yt = z + (tmp - z) / max(1.0, d / R)      # proj onto B(z, R)
        t += 1
    end

    # timed out with unevaluated iterations: evaluate them once so their progress is not lost
    if timed_out && W > 0 && last_checked < t - 1
        lb = certificate_lower_bound(lmo, z, R, mu, W, a_sum, k_sum, Q_sum)       # 1 LMO call
        lmo_calls += 1
        cert_lmo_calls += 1
        xbar = x_sum ./ W
        ub = f(xbar)
        best_lb = max(best_lb, lb)
        if ub < best_ub
            best_ub = ub
            best_x .= xbar
        end
        callback === nothing || callback((iter=t - 1, lmo_calls=lmo_calls, cert_lmo_calls=cert_lmo_calls,
                                          lb=best_lb, ub=best_ub, x=best_x))
    end
    verbose && timed_out && println("time limit of $(time_limit) s reached after $(t - 1) iterations")

    iters = timed_out ? t - 1 : min(t, maxiter)       # completed iterations
    return best_x, (lb=best_lb, ub=best_ub, gap=best_ub - best_lb, iters=iters,
                    lmo_calls=lmo_calls, cert_lmo_calls=cert_lmo_calls, timed_out=timed_out)
end

function certificate_lower_bound(lmo, z, R, mu, W, a_sum, k_sum, Q_sum)
    ac    = a_sum ./ W                    # c - z
    kappa = k_sum / W - mu / 2 * dot(ac, ac)
    Qh    = Q_sum ./ W
    sigma = dot(Qh, compute_extreme_point(lmo, -Qh))   # σ_X(Q̂)
    # minimize μ/2 |y - c|² + <Q̂, y> over B(z, R):  y* = proj(c - Q̂/μ)
    w = ac .- Qh ./ mu                    # (c - Q̂/μ) - z
    ys_minus_z = w ./ max(1.0, norm(w) / R)
    diff = ys_minus_z .- ac               # y* - c
    return mu / 2 * dot(diff, diff) + dot(Qh, z .+ ys_minus_z) + kappa - sigma
end