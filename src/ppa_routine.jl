"""
    This function implements the proximal point algorithm with staged accuracy targets. To avoid unnecessarily accurate and long inner solves in the early stages,
    we make use of the convergence guarantee of inexact PPA being agnostic of the specific choice of the starting point x0. Thus, we stage the solving process by gradually
    decreasing the target gap until we reach the desired accuracy. By warm-starting the inner solver, we keep the progress of the previous stages while maintaining lower
    computational cost for early stages. The final stage is solved to the desired accuracy.    
"""
function proximal_point_staged(f, grad_f!, x0, rho, lmo, R, G;
                               f_star,                 # known optimum (test problems)
                               primal_tol=1e-4,        # final primal-gap target
                               eps_p0=nothing,         # first-stage target (default: half the initial gap)
                               shrink=0.5,             # ε_p multiplier per stage
                               inner_check_every=100,
                               max_outer_total=typemax(Int),
                               verbose=false)
    lambda = 1 / (2 * rho)
    mu     = 1 / lambda - rho
    L      = G + 2 * rho * R                   # subproblem Lipschitz constant on B(xk, R)
    c      = 4 * (1 + 1 / (lambda * mu))       # δ = ε_p / c

    gap(x) = f(x) - f_star

    xk    = copy(x0)
    g     = gap(xk)
    eps_p = max(eps_p0 === nothing ? shrink * g : eps_p0, primal_tol)

    history = NamedTuple[]
    total   = 0
    stage   = 0
    while true
        stage += 1
        delta = eps_p / c                                # inner accuracy for this stage
        K     = max(1, ceil(Int, 4 * max(g, 0.0) / eps_p))   # = 8Δ/(λ ε_j²) with Δ = current gap
        verbose && println("stage $stage: eps_p=$eps_p  delta=$delta  budget=$K  gap=$g")

        k = 0
        while k < K && g > eps_p && total < max_outer_total
            xc = copy(xk)                                # freeze prox center for the closures
            prox_func(z) = f(z) + norm(z - xc)^2 / (2 * lambda)
            function prox_grad!(storage, z)
                grad_f!(storage, z)
                storage .+= (z .- xc) ./ lambda
                return storage
            end
            xk, stats = asgari_strongly_convex(prox_func, prox_grad!, lmo, xc, mu, R, L;
                                               tol=delta, check_every=inner_check_every)
            g = gap(xk)
            k += 1; total += 1
            push!(history, (stage=stage, outer=total, eps_p=eps_p, gap=g,
                            inner_iters=stats.iters, inner_gap=stats.gap))
        end

        # done: final target reached, final stage's budget spent, or global cap hit
        if g <= primal_tol || eps_p <= primal_tol || total >= max_outer_total
            break
        end
        eps_p = max(shrink * eps_p, primal_tol)          # next stage (warm start: xk carries over)
    end
    return xk, history
end