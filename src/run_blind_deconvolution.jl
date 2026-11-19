using WeaklyConvexProjectionFree
using FrankWolfe
using LinearAlgebra

# read out SLURM parameters
d1 = parse(Int, ARGS[1])
d2 = parse(Int, ARGS[2])
m = parse(Int, ARGS[3])
seed = parse(Int, ARGS[4])

delta = 1e-4

B = BlindDeconvolution(seed, d1, d2, m)

# variable is the stacked vector z = [x; y] ∈ ℝ^{d1+d2}
d = d1 + d2
zstar = WeaklyConvexProjectionFree.solution(B)
norm_z_star = norm(zstar)   # = √2, since x* and y* are unit vectors
R = 2.2 * norm_z_star   # ensures the feasible region is contained in B(zk, R) for every prox-center zk
lmo = FrankWolfe.LpNormBallLMO{2}(1.1 * norm_z_star)    # ensures feasibility of the optimal solution (x*, y*)
z0 = FrankWolfe.compute_extreme_point(lmo, zeros(d))    # constant vector, x0 ≠ 0 and y0 ≠ 0 (z = 0 is stationary)

rho = WeaklyConvexProjectionFree.weak_convexity_modulus(B)
lambda = 1 / (2 * rho)
mu = 1 / lambda - rho
G = rho * (1.5 * R)     # ‖∂f(z)‖ ≤ ρ‖z‖ on the feasible region, so this is a valid (conservative) bound

f, grad! = WeaklyConvexProjectionFree.oracles(B)
f_star = f(zstar)

t_start = time()
z, history = WeaklyConvexProjectionFree.proximal_point_staged(f, grad!, z0, rho, lmo, R, G;
                                                              f_star=f_star, primal_tol=delta, verbose=true, shrink=0.5,
                                                              dist_to_solution=z -> WeaklyConvexProjectionFree.dist_to_solution(B, z),
                                                              file_name=joinpath(@__DIR__, "..", "output", "blind_deconvolution_$(d1)_$(d2)_$(m)_$(seed).csv"))
t_total = time() - t_start

println("Total time: $(round(t_total; digits=2)) s")

display("Final gap: $(f(z) - f_star)")
display(history)
