function schedule_phase_retrieval()
    
    # experiment parameters
    dimensions = [(10, 30), (50, 150), (100, 300)]
    seeds = [0, 1, 2, 3, 4]

    # desired primal gap accuracy
    delta = 1e-4

    for (d, m) in dimensions
        for seed in seeds
            P = PhaseRetrieval(seed, d, m)

            norm_x_star = norm(P.xstar)
            R = 2.2 * norm_x_star   # ensures the feasible region is contained in B(xk, R) for every prox-center xk
            lmo = FrankWolfe.LpNormBallLMO{2}(1.1 * norm_x_star)    # ensures feasibility of optimal solution
            x0 = compute_extreme_point(lmo, zeros(d))

            rho = weak_convexity_modulus(P)
            lambda = 1 / (2 * rho)
            mu = 1 / lambda - rho
            G = rho * (1.5 * R)
            f, grad! = oracles(P)

            xk, history = proximal_point_staged(f, grad!, x0, rho, lmo, R, G;
                                                f_star=0.0,
                                                primal_tol=delta,
                                                inner_check_every=100,
                                                verbose=true)

            println("seed=$seed  d=$d  m=$m  gap=$(f(xk))")
        end
    end