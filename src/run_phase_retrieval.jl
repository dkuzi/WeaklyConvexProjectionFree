using WeaklyConvexProjectionFree
using LinearAlgebra
using FrankWolfe

# Read out SLURM parameters
d = parse(Int, ARGS[1])
m = parse(Int, ARGS[2])
seed = parse(Int, ARGS[3])

delta = 1e-4

P = PhaseRetrieval(seed, d, m)

norm_x_star = norm(P.xstar)
R = 2.2 * norm_x_star   # ensures the feasible region is contained in B(xk, R) for every prox-center xk
lmo = FrankWolfe.LpNormBallLMO{2}(1.1 * norm_x_star)    # ensures feasibility of optimal solution
x0 = FrankWolfe.compute_extreme_point(lmo, zeros(d))

rho = WeaklyConvexProjectionFree.weak_convexity_modulus(P)
lambda = 1 / (2 * rho)
mu = 1 / lambda - rho
G = rho * (1.5 * R)

f, grad! = WeaklyConvexProjectionFree.oracles(P)
f_star = f(P.xstar)

t_start = time()
x, history =WeaklyConvexProjectionFree.proximal_point_staged(f, grad!, x0, rho, lmo, R, G; 
                                                                f_star=f_star, primal_tol=delta, verbose=true, shrink=0.5,
                                                                dist_to_solution=x -> WeaklyConvexProjectionFree.dist_to_solution(P, x),
                                                                file_name=joinpath(@__DIR__, "..", "output", "phase_retrieval_$(d)_$(m)_$(seed).csv"))
t_total = time() - t_start

println("Total time: $(round(t_total; digits=2)) s")

display("Final gap: $(f(x) - f_star)")
display(history)