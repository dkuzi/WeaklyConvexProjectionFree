"""
    BatchedPPA

Anytime batched projection-free method ("An anytime batched projection-free method"):

* `sc_solve`  – Section 2: the strongly convex solver (Theorem 1). Uses a linear
  minimization oracle over X, plus radial rescalings onto balls (the only "projections").
* `wc_ppa`    – Section 3: the weakly convex corollary (Corollary 2). A proximal point
  method whose subproblems  H_z(u) = f(u) + ρ‖u − z‖²  are solved by `sc_solve`.

Oracle conventions
* `lmo(c)`   returns some x ∈ argmin_{x ∈ X} ⟨c, x⟩.
* `gH(u)`    returns a subgradient of H at u (any u in the enclosing ball).
* `gf(u)`    returns a subgradient of f at u.
"""
module BatchedPPA

using LinearAlgebra

export sc_solve, wc_ppa, proj_ball!, SCResult, WCResult

# ---------------------------------------------------------------------------
# Radial rescaling  Π_{B(c,a)}(v) = c + (v − c) / max{1, ‖v − c‖/a}, in place.
# ---------------------------------------------------------------------------
function proj_ball!(v::AbstractVector, c::AbstractVector, a::Real)
    s = norm(v .- c) / a
    if s > 1
        @. v = c + (v - c) / s
    end
    return v
end

function proj_ball!(v::AbstractVector, a::Real)   # ball centered at 0
    s = norm(v) / a
    s > 1 && (v ./= s)
    return v
end

# ---------------------------------------------------------------------------
# Section 2: anytime strongly convex solver
# ---------------------------------------------------------------------------
struct SCResult{V}
    x::V              # feasible output x̄_T (weighted average of LMO outputs)
    y::V              # last subgradient query point y_{T+1}
    ybar::V           # ȳ_T = 2 Σ t y_t / (T(T+1))
    blocks::Int       # completed blocks T
    n_subgrad::Int    # subgradient calls  (= T)
    n_lmo::Int        # LMO calls          (= Σ b_t)
end

"""
    sc_solve(gH, lmo, z, R, L, μ, T; callback = nothing)

Minimize an `L`-Lipschitz, `μ`-strongly convex `H` over compact convex `X ⊆ B(z, R)`, `z ∈ X`.
Runs `T` blocks; after block t, the output satisfies `H(x̄_t) − min_X H ≤ 16L²/(μ(t+1))`.

Block t:   b_t = ⌈μ²R² t / L²⌉ dual/LMO steps with y_t held fixed,
               x_{t,r} ∈ argmin_X ⟨−Q_{t,r}, x⟩,
               Q_{t,r+1} = Π_{B(0,L)}(Q_{t,r} + (μ/b_t)(y_t − x_{t,r})),
           then one subgradient step
               y_{t+1} = Π_{B(z,R)}(y_t − 2/(μ(t+1)) (g_H(y_t) + Q̄_t)),
           with Q̄_t the average of the pre-update duals Q_{t,1..b_t}.
Each LMO output gets averaging weight t/b_t.

`callback(t, x̄_t)` is called after each completed block; return `true` to stop early
(anytime use: the current x̄_t is always feasible and certified).
"""
function sc_solve(gH, lmo, z::AbstractVector, R::Real, L::Real, μ::Real, T::Integer;
                  callback = nothing)
    @assert R > 0 && L > 0 && μ > 0
    F = float(eltype(z))
    y    = Vector{F}(z)
    Q    = zeros(F, length(z))
    Qsum = similar(Q)
    xblk = similar(Q)
    xbar = Vector{F}(z)          # before block 1 completes, z is the feasible output
    ybar = zeros(F, length(z))
    W = 0.0                      # Σ_{s ≤ t} s
    n_lmo = 0
    c = μ^2 * R^2 / L^2
    tdone = 0

    for t in 1:T
        bt = max(1, ceil(Int, c * t))
        fill!(Qsum, 0); fill!(xblk, 0)
        η = μ / bt
        for _ in 1:bt
            Qsum .+= Q                                   # pre-update dual
            x = lmo(-Q)                                  # argmin_X ⟨−Q, x⟩
            xblk .+= x
            @. Q += η * (y - x)
            proj_ball!(Q, L)
        end
        n_lmo += bt

        g = gH(y)
        W += t
        ybar .+= (t / W) .* (y .- ybar)                  # ȳ uses y_t (before update)
        @. y -= (2 / (μ * (t + 1))) * (g + Qsum / bt)
        proj_ball!(y, z, R)

        # block t has total weight t, i.e. weight t/b_t per LMO output
        @. xbar += (t / W) * (xblk / bt - xbar)
        tdone = t
        callback !== nothing && callback(t, xbar) === true && break
    end
    return SCResult(xbar, y, ybar, tdone, tdone, n_lmo)
end

# ---------------------------------------------------------------------------
# Section 3: anytime weakly convex proximal point method
# ---------------------------------------------------------------------------
struct WCResult{V}
    z::V                    # selected output ẑ_K = z_{k*−1}
    bound::Float64          # certified bound on ‖∇φ_{1/(2ρ)}(ẑ_K)‖²  (min of the scores)
    rate_bound::Float64     # 64ρGR/K from Corollary 2
    kstar::Int
    stages::Int             # completed stages K
    zlast::V                # last center z_K
    n_subgrad::Int
    n_lmo::Int
    history::Vector{NamedTuple{(:k, :Tk, :step2, :score, :best), Tuple{Int,Int,Float64,Float64,Float64}}}
end

"""
    wc_ppa(gf, lmo, z0, R, ρ, G, K; callback = nothing, verbose = false)

Find a near-stationary point of `f + ι_X`, where `f` is `ρ`-weakly convex and `G`-Lipschitz
(subgradients bounded by `G`) on a neighborhood of `B(z0, 2R)`, `z0 ∈ X`, `diam(X) ≤ R`.

Stage k: run `sc_solve` on  H_{z_{k−1}}(u) = f(u) + ρ‖u − z_{k−1}‖²
         (μ = ρ, L = G + 2ρR, ball B(z_{k−1}, R)) for T_k = ⌈16L² k/(ρGR)⌉ blocks; z_k = output.
Output after stage K: ẑ_K = z_{k*−1},  k* ∈ argmin_{k ≤ K} 8ρ²‖z_k − z_{k−1}‖² + 16ρGR/k,
which certifies  ‖∇φ_{1/(2ρ)}(ẑ_K)‖² ≤ that minimum ≤ 64ρGR/K.

`K` is only a cap; `callback(k, ẑ_k, bound)` runs after every stage and may return `true`
to stop (anytime use).
"""
function wc_ppa(gf, lmo, z0::AbstractVector, R::Real, ρ::Real, G::Real, K::Integer;
                callback = nothing, verbose::Bool = false)
    @assert R > 0 && ρ > 0 && G ≥ 0
    F = float(eltype(z0))
    z0v = Vector{F}(z0)
    if G == 0   # f constant on X: z0 is exactly stationary
        return WCResult(z0v, 0.0, 0.0, 0, 0, z0v, 0, 0,
                        NamedTuple{(:k,:Tk,:step2,:score,:best),Tuple{Int,Int,Float64,Float64,Float64}}[])
    end
    L = G + 2ρ * R
    zprev = copy(z0v)
    zhat  = copy(z0v)
    best  = Inf
    kstar = 0
    nsg = 0; nlmo = 0
    hist = NamedTuple{(:k,:Tk,:step2,:score,:best),Tuple{Int,Int,Float64,Float64,Float64}}[]
    kdone = 0

    for k in 1:K
        Tk = ceil(Int, 16L^2 * k / (ρ * G * R))
        center = zprev
        gH = u -> gf(u) .+ (2ρ) .* (u .- center)         # subgradient of H_{z_{k−1}}
        res = sc_solve(gH, lmo, center, R, L, ρ, Tk)
        zk = res.x
        nsg += res.n_subgrad; nlmo += res.n_lmo

        step2 = sum(abs2, zk .- zprev)
        score = 8ρ^2 * step2 + 16ρ * G * R / k            # bound (17) on ‖∇φ(z_{k−1})‖²
        if score < best
            best = score; kstar = k; zhat = copy(zprev)
        end
        push!(hist, (k = k, Tk = Tk, step2 = step2, score = score, best = best))
        verbose && println("stage $k: T_k=$Tk  ‖z_k−z_{k−1}‖²=$(round(step2, sigdigits=4))  ",
                           "score=$(round(score, sigdigits=4))  best=$(round(best, sigdigits=4))")
        zprev = zk
        kdone = k
        callback !== nothing && callback(k, zhat, best) === true && break
    end
    return WCResult(zhat, best, 64ρ * G * R / kdone, kstar, kdone, zprev, nsg, nlmo, hist)
end

end # module
