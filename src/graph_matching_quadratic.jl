# Original graph matching formulation (kept for reference and comparison):
#
#     min_{P ∈ B_n}  f(P) = Σ_{(i,j) ∈ Ω} |A_ij - (P B Pᵀ)_ij|,      B_n = {P ≥ 0, P1 = 1, Pᵀ1 = 1}.
#
# ℓ1 (convex) of a quadratic map: weakly convex and nonconvex. Ω is all entries by default.
# Instances (GraphMatching, random_instance, QAPLIB loading, rounding) are shared with graph_matching.jl.
#
# Run from the project root:
#     julia --project=. src/graph_matching_quadratic.jl [time_limit] [instance] [noise] [seed] [method]
#
#   instance: a number n (synthetic graph) or the name of a QAPLIB file, e.g. bur26a (matrix B is used)
#   method:   ppa (default) or pgd

include("graph_matching.jl")      # instances; its own run block is not executed

"""
    quadratic_oracles(P) -> (f, grad_f!)

Objective and subgradient oracle: with S = sign(X B Xᵀ - A) on Ω (0 elsewhere), g = S X Bᵀ + Sᵀ X B.
Both are valid for any n×n matrix X (also outside the polytope).
"""
function quadratic_oracles(P::GraphMatching)
    A, B, mask = P.A, P.B, P.mask
    f(X) = sum(abs, (X * B * X' .- A) .* mask)
    function grad_f!(G, X)
        XB  = X * B
        XBt = X * B'
        S = sign.(XB * X' .- A) .* mask
        mul!(G, S, XBt)
        mul!(G, S', XB, 1.0, 1.0)
        return G
    end
    return f, grad_f!
end

"""
    quadratic_constants(P) -> (rho, R, G)

- rho = 2 √|Ω| ‖B‖₂ : f = ‖·‖₁ ∘ c with c(X + H) = c(X) + c'(X)H + H B Hᵀ (up to sign), and for every sign
  matrix S supported on Ω:  |⟨S, H B Hᵀ⟩| ≤ ‖S‖₂ ‖B‖₂ ‖H‖_F² ≤ √|Ω| ‖B‖₂ ‖H‖_F².
- R = √(2n)         : Frobenius diameter of B_n, so B_n ⊂ B(x_t, R) for every x_t ∈ B_n.
- G = 2 √|Ω| ‖B‖₂ (1 + R) : bound on ‖subgradient‖_F on the balls B(x_t, R), where ‖X‖₂ ≤ 1 + R.
"""
function quadratic_constants(P::GraphMatching)
    c = sqrt(count(P.mask)) * opnorm(P.B)
    R = sqrt(2 * P.n)
    return 2c, R, 2c * (1 + R)
end

"""
    setup_quadratic_matching(P::GraphMatching)

Same fields as `setup_graph_matching`. f ≥ 0, so `f_star = 0` if the planted permutation fits exactly.
"""
function setup_quadratic_matching(P::GraphMatching)
    f, grad_f! = quadratic_oracles(P)
    lmo = FrankWolfe.BirkhoffPolytopeLMO()
    rho, R, G = quadratic_constants(P)
    x0 = Matrix(FrankWolfe.compute_extreme_point(lmo, zeros(P.n, P.n)))
    f_lower = 0.0
    f_star = P.Pstar !== nothing && f(P.Pstar) <= 1e-8 ? 0.0 : nothing
    dist_to_solution = P.Pstar === nothing ? nothing : X -> norm(X - P.Pstar)
    return (; P, f, grad_f!, lmo, x0, rho, R, G, f_lower, f_star, dist_to_solution)
end

# PPA / PGD with the same settings as the scripts of the penalized formulation (also used by the comparison test)
function run_ppa(S, time_limit, file; verbose=false)
    gap0 = S.f(S.x0) - S.f_lower
    common = (time_limit=time_limit, inner_check_every=100, dist_to_solution=S.dist_to_solution,
              file_name=file, verbose=verbose)
    if S.f_star !== nothing
        return first(proximal_point_staged(S.f, S.grad_f!, S.x0, S.rho, S.lmo, S.R, S.G;
                                           f_star=S.f_star, primal_tol=1e-2 * gap0, common...))
    end
    epsilon = sqrt(16 * 0.02 * gap0 * 2 * S.rho)     # inner accuracy σ ≈ 2% of the initial gap
    return first(proximal_point(S.f, S.grad_f!, S.x0, S.rho, S.lmo, S.R, S.G; epsilon=epsilon, common...))
end

run_pgd(S, time_limit, file; verbose=false, log_every=100) =
    first(projected_subgradient(S.f, S.grad_f!, S.x0, project_birkhoff;
                                f_star=S.f_star, primal_tol=1e-2 * (S.f(S.x0) - S.f_lower), alpha0=1.0,
                                max_iter=typemax(Int), time_limit=time_limit, log_every=log_every,
                                dist_to_solution=S.dist_to_solution, file_name=file,
                                verbose=verbose, print_every=10_000))

# ---------------------------------------------------------------------------------------------------
if abspath(PROGRAM_FILE) == @__FILE__
    time_limit = isempty(ARGS) ? 3600.0 : parse(Float64, ARGS[1])
    instance   = length(ARGS) < 2 ? "50" : ARGS[2]
    noise      = length(ARGS) < 3 ? 0.0 : parse(Float64, ARGS[3])
    seed       = length(ARGS) < 4 ? 0 : parse(Int, ARGS[4])
    method     = length(ARGS) < 5 ? "ppa" : ARGS[5]
    method in ("ppa", "pgd") || error("method must be ppa or pgd")

    n = tryparse(Int, instance)
    P = n === nothing ? planted_instance(read_qaplib(instance_path(instance))[2]; noise=noise, seed=seed) :
                        random_instance(n; noise=noise, seed=seed)
    S = setup_quadratic_matching(P)
    name = n === nothing ? first(splitext(basename(instance))) : instance
    file = joinpath(@__DIR__, "..", "output", "graph_matching_quadratic_$(method)_$(name)_$(noise)_$(seed).csv")
    println("instance=$name  n=$(P.n)  noise=$noise  rho=$(S.rho)  f(x0)=$(S.f(S.x0))")

    x = method == "ppa" ? run_ppa(S, time_limit, file; verbose=true) :
                          run_pgd(S, time_limit, file; verbose=true, log_every=1000)
    println("final f=$(S.f(x))  edge mismatch (rounded)=$(edge_mismatch(P, x))  accuracy=$(matching_accuracy(P, x))")
end
