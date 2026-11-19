"""
    This function implements the adapted algorithm of Asgari & Neely to the strongly convex setting as proposed in [add link to thesis here].
    We keep track of a best lower bound and terminate the solving process when the gap between our current best value and the best lower bound reaches the desired tolerance.
    This may not always be the true gap to the optimal value but the certificate does not need to know the optimal solution to provide a valid lower bound.
"""
function asgari_strongly_convex(f, grad!, lmo, x0, mu, R, G;
                                maxiter=0, tol=1e-2, check_every=1, verbose=false)
    if maxiter == 0
        maxiter = ceil(Int, 16 * G^2 / (mu * tol))
    elseif maxiter > 0
        tol = 16 * G^2 / (mu * (maxiter + 1))
    end
    n = length(x0)
    z = x0                       # ball center, z ∈ X

    Q    = zeros(n)              # Q_{t,1}, carried across blocks
    Qbar = zeros(n)
    yt   = copy(x0)
    gt   = zeros(n)
    tmp  = zeros(n)
    a    = zeros(n)

    # accumulators (unnormalized weight t)
    W     = 0.0
    x_sum = zeros(n)             # Σ_t (t/b_t) Σ_r x_{t,r}  (total weight W)
    a_sum = zeros(n)             # Σ_t t (a_t - z)
    k_sum = 0.0                  # Σ_t t (f(y_t) - |g_t|²/(2μ) + μ/2 |a_t - z|²)
    Q_sum = zeros(n)             # Σ_t t Q̄_t

    best_lb, best_ub = -Inf, Inf
    best_x = copy(x0)
    lmo_calls      = 0           # all LMO calls (dual block + certificate)
    cert_lmo_calls = 0           # LMO calls made by the certificate only
    t = 1
    while t <= maxiter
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
            xbar = x_sum ./ W
            ub = f(xbar)
            best_lb = max(best_lb, lb)
            if ub < best_ub
                best_ub = ub
                best_x .= xbar
            end
            verbose && println("t=$t  ub=$best_ub  lb=$best_lb  gap=$(best_ub - best_lb)")
            best_ub - best_lb <= tol && break
        end

        # ---- primal step ----
        @. tmp = yt - 2 / (mu * (t + 1)) * (gt + Qbar)
        d = norm(tmp .- z)
        @. yt = z + (tmp - z) / max(1.0, d / R)      # proj onto B(z, R)
        t += 1
    end
    return best_x, (lb=best_lb, ub=best_ub, gap=best_ub - best_lb, iters=min(t, maxiter),
                    lmo_calls=lmo_calls, cert_lmo_calls=cert_lmo_calls)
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