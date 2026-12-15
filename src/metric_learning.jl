# Low-rank metric learning with a pairwise hinge loss, in the format of lowrank_classification.jl / matrix_completion.jl:
#
#     min_{‖W‖* ≤ δ}  f(W) = (1/|P|) Σ_{(i,j) ∈ P} max(0, m + s_ij (‖Wᵀ(x_i - x_j)‖² - τ))
#
# s_ij = +1 for a pair of the same class and -1 otherwise, τ is the distance threshold and m the margin: same-class
# pairs should end up closer than τ - m, different-class pairs farther than τ + m. W is d×k, the learned metric is
# W Wᵀ, and the nuclear norm ball makes it low rank (LMO: FrankWolfe.NuclearNormBallLMO).
#
# - nonsmooth (the hinge has kinks), nonconvex: a different-class pair is a hinge of a concave quadratic;
# - weakly convex: max(0, c - q) + q = max(q, c) is convex for q(W) = ‖WᵀΔ‖², so f + (1/|P|) Σ_{s=-1} ‖WᵀΔ_ij‖² is
#   convex, and ρ = 2 λ_max( (1/|P|) Σ_{s=-1} Δ_ij Δ_ijᵀ ) is a modulus (same-class pairs are convex and count as 0);
# - P is a fixed list of `npairs` random pairs (60 000 images give 1.8·10⁹ pairs); the differences are formed per batch.
#
# This file only defines the problem; it has no run block. Use it from a script or the REPL:
#     include("src/metric_learning.jl");  S = setup_metric_learning()

using WeaklyConvexProjectionFree
using FrankWolfe
using LinearAlgebra
using Random
using SparseArrays
using StableRNGs

"""
    read_idx(path)

Read an IDX file (the "ubyte" format of MNIST / Fashion-MNIST): two zero bytes, a type byte (only 0x08, unsigned
byte), the number of dimensions, the dimensions as big-endian UInt32, then the data with the last index fastest.
Returns a UInt8 array with the dimensions in reverse order (Julia is column-major), so images come as 28×28×N with
the first index running along a pixel row.
"""
function read_idx(path)
    open(path, "r") do io
        read(io, UInt16) == 0 || error("$path is not an IDX file")
        read(io, UInt8) == 0x08 || error("only unsigned byte IDX files are supported")
        dims = [Int(ntoh(read(io, UInt32))) for _ in 1:Int(read(io, UInt8))]
        data = read(io, prod(dims))
        length(data) == prod(dims) || error("$path is truncated")
        return reshape(data, reverse(dims)...)
    end
end

"""
    load_fashion_mnist(folder; split=:train) -> (X, y)

`X` is 784×60000 (`split=:test`: 784×10000; Float64, pixels in [0, 1], one image per column; the pixel order is
row-major within an image), `y` the classes in 1:10 (the file has 0:9).
"""
function load_fashion_mnist(folder; split=:train)
    prefix = split == :train ? "train" : split == :test ? "t10k" : throw(ArgumentError("split must be :train or :test"))
    images = read_idx(joinpath(folder, "$prefix-images-idx3-ubyte"))
    labels = read_idx(joinpath(folder, "$prefix-labels-idx1-ubyte"))
    size(images, 3) == length(labels) || error("images and labels do not match")
    return reshape(Float64.(images) ./ 255, size(images, 1) * size(images, 2), :), Int.(labels) .+ 1
end

struct MetricLearning
    X::Matrix{Float64}      # d×N features (scaled so that the median squared pair distance is 1)
    y::Vector{Int}
    I::Vector{Int32}        # the pair list: pair p is (I[p], J[p]), I[p] ≠ J[p]
    J::Vector{Int32}
    sgn::Vector{Float64}    # s_p: +1 same class, -1 different classes
    k::Int                  # columns of W
    tau::Float64
    margin::Float64
end

"Buffers of `metric_loss_grad!`: a block of differences Δ (d×chunk) and their images WᵀΔ (k×chunk)."
struct PairWorkspace
    D::Matrix{Float64}
    U::Matrix{Float64}
end
PairWorkspace(d, k, chunk) = PairWorkspace(Matrix{Float64}(undef, d, chunk), Matrix{Float64}(undef, k, chunk))

# the differences x_i - x_j of the pairs idx[lo:hi] as columns of a d×m view
function pair_differences!(ws::PairWorkspace, P::MetricLearning, idx, lo, hi)
    d = size(P.X, 1)
    m = hi - lo + 1
    D = view(ws.D, :, 1:m)
    for c in 1:m
        p = idx[lo + c - 1]
        i, j = P.I[p], P.J[p]
        @inbounds for r in 1:d
            D[r, c] = P.X[r, i] - P.X[r, j]
        end
    end
    return D
end

"""
    metric_loss_grad!(G, P, W, idx, ws) -> mean hinge loss on the pairs `idx`

If `G` is not `nothing`, it is overwritten with a subgradient of that mean. For an active pair (positive hinge) the
subgradient is 2 s Δ (WᵀΔ)ᵀ; inactive pairs, including those exactly at the kink, contribute 0. The pairs are processed
in blocks of `size(ws.U, 2)` to bound the memory.
"""
function metric_loss_grad!(G, P::MetricLearning, W, idx, ws::PairWorkspace)
    n, chunk, k = length(idx), size(ws.U, 2), P.k
    total = 0.0
    G === nothing || fill!(G, 0.0)
    for lo in 1:chunk:n
        hi = min(lo + chunk - 1, n)
        m = hi - lo + 1
        D = pair_differences!(ws, P, idx, lo, hi)
        U = view(ws.U, :, 1:m)
        mul!(U, transpose(W), D)
        for c in 1:m
            s = P.sgn[idx[lo + c - 1]]
            z = 0.0
            for r in 1:k
                z += U[r, c]^2
            end
            h = P.margin + s * (z - P.tau)
            if h > 0
                total += h
                if G !== nothing
                    w = 2s / n
                    for r in 1:k
                        U[r, c] *= w
                    end
                end
            elseif G !== nothing
                for r in 1:k
                    U[r, c] = 0.0
                end
            end
        end
        G === nothing || mul!(G, D, transpose(U), 1.0, 1.0)
    end
    return total / n
end

"""
    pair_accuracy(P, W, idx, ws)

Share of the pairs `idx` on the right side of the threshold: ‖WᵀΔ‖² < τ for same-class pairs, > τ otherwise.
"""
function pair_accuracy(P::MetricLearning, W, idx, ws::PairWorkspace)
    n, chunk = length(idx), size(ws.U, 2)
    correct = 0
    for lo in 1:chunk:n
        hi = min(lo + chunk - 1, n)
        D = pair_differences!(ws, P, idx, lo, hi)
        U = view(ws.U, :, 1:hi - lo + 1)
        mul!(U, transpose(W), D)
        for c in 1:size(U, 2)
            z = sum(abs2, view(U, :, c))
            correct += (z < P.tau) == (P.sgn[idx[lo + c - 1]] > 0)
        end
    end
    return correct / n
end

"""
    metric_oracles(P; eval_idx=all pairs, chunk=1024) -> (f, grad_f!)

`f` is the objective on the pairs `eval_idx` (a fixed subset gives an unbiased, cheaper estimate of the objective on the
whole list). `grad_f!(G, W)` is a subgradient on the whole list, which costs a full pass over all pairs.
"""
function metric_oracles(P::MetricLearning; eval_idx=1:length(P.I), chunk=1024)
    ws = PairWorkspace(size(P.X, 1), P.k, chunk)
    f(W) = metric_loss_grad!(nothing, P, W, eval_idx, ws)
    grad_f!(G, W) = (metric_loss_grad!(G, P, W, 1:length(P.I), ws); G)
    return f, grad_f!
end

"""
    metric_batch_oracle(P, batchsize; seed=0, chunk=1024) -> stoch_grad!

Unbiased subgradient estimate of f: `batchsize` pairs of the list are drawn without replacement at every call (a partial
Fisher-Yates shuffle, O(batchsize)) and the differences are formed for them only.
"""
function metric_batch_oracle(P::MetricLearning, batchsize; seed=0, chunk=1024)
    npairs = length(P.I)
    1 <= batchsize <= npairs || throw(ArgumentError("batchsize must lie between 1 and the number of pairs"))
    rng = StableRNG(seed)
    order = collect(1:npairs)
    ws = PairWorkspace(size(P.X, 1), P.k, min(chunk, batchsize))
    function stoch_grad!(G, W)
        if batchsize < npairs
            @inbounds for i in 1:batchsize
                j = rand(rng, i:npairs)
                order[i], order[j] = order[j], order[i]
            end
            metric_loss_grad!(G, P, W, view(order, 1:batchsize), ws)
        else
            metric_loss_grad!(G, P, W, 1:npairs, ws)
        end
        return G
    end
    return stoch_grad!
end

# (max ‖Δ‖ over same-class pairs, max ‖Δ‖ over different-class pairs) on the pair list
function pair_distance_maxima(P::MetricLearning; chunk=20_000)
    ws = PairWorkspace(size(P.X, 1), 1, chunk)
    max_same, max_diff = 0.0, 0.0
    for lo in 1:chunk:length(P.I)
        hi = min(lo + chunk - 1, length(P.I))
        D = pair_differences!(ws, P, 1:length(P.I), lo, hi)
        for c in 1:size(D, 2)
            nn = sqrt(sum(abs2, view(D, :, c)))
            if P.sgn[lo + c - 1] > 0
                max_same = max(max_same, nn)
            else
                max_diff = max(max_diff, nn)
            end
        end
    end
    return max_same, max_diff
end

"""
    weak_convexity_modulus(P) -> ρ

ρ = 2 λ_max(A), A = (1/|P|) Σ_{different-class pairs} Δ Δᵀ = X L Xᵀ / |P| with L the Laplacian of the graph of those
pairs (so λ_max is found with sparse products, never forming the differences). Power iteration, 5% margin, capped by
the trace bound.
"""
function weak_convexity_modulus(P::MetricLearning; iters=1000, tol=1e-9, seed=0)
    N, np = size(P.X, 2), length(P.I)
    diff = P.sgn .< 0
    A = sparse(Int.(P.I[diff]), Int.(P.J[diff]), 1.0, N, N)
    Lap = spdiagm(0 => vec(sum(A; dims=1)) .+ vec(sum(A; dims=2))) - A - A'
    apply(v) = P.X * (Lap * (P.X' * v)) ./ np
    v = randn(StableRNG(seed), size(P.X, 1)); v ./= norm(v)
    lam = 0.0
    for _ in 1:iters
        w = apply(v)
        new = norm(w)
        v .= w ./ new
        abs(new - lam) <= tol * new && (lam = new; break)
        lam = new
    end
    trace_bound = sum(P.X .* (P.X * Lap)) / np         # trace of A, an upper bound of λ_max(A)
    return 2 * min(1.05 * lam, trace_bound)
end

# --- evaluation on the test set ---------------------------------------------------------------------------------
# W enters only through ‖Wᵀ(x - y)‖ = ‖ΣUᵀ(x - y)‖ for W = UΣVᵀ, so images are embedded by the r×d matrix (UΣ)ᵀ, with
# r the numerical rank of W (singular values below 1e-6 σ_max are dropped, which changes distances negligibly).
function metric_factor(W; rtol=1e-6)
    F = svd(W)
    r = max(1, count(>(rtol * F.S[1]), F.S))
    return Matrix((F.U[:, 1:r] .* transpose(F.S[1:r]))'), r
end

# hinge objective, recalls and accuracy over ALL unordered pairs of the embedded images E (r×n), with the labels y
function all_pair_statistics(E, y, tau, margin; chunk=500)
    n = size(E, 2)
    sq = vec(sum(abs2, E; dims=1))
    loss = 0.0
    same_ok = same_n = diff_ok = diff_n = 0
    for lo in 1:chunk:n
        hi = min(lo + chunk - 1, n)
        Gm = transpose(E) * view(E, :, lo:hi)                    # n × chunk inner products
        for j in lo:hi, i in (j + 1):n
            z = max(sq[j] + sq[i] - 2 * Gm[i, j - lo + 1], 0.0)
            if y[i] == y[j]
                same_n += 1
                same_ok += z < tau
                loss += max(0.0, margin + z - tau)
            else
                diff_n += 1
                diff_ok += z >= tau
                loss += max(0.0, margin - z + tau)
            end
        end
    end
    np = same_n + diff_n
    same_recall, diff_recall = same_ok / same_n, diff_ok / diff_n
    return (; objective=loss / np, same_recall, diff_recall, balanced_accuracy=(same_recall + diff_recall) / 2,
            accuracy=(same_ok + diff_ok) / np, npairs=np)
end

"""
    evaluate_test(S, W)

Quality of the metric W on the Fashion-MNIST test images (10 000, scaled like the training images), with the objective
of the problem (same τ and margin) over all 5·10⁷ unordered test pairs:
- `objective`: the average hinge loss, comparable to the training objective `f`;
- `same_recall`: share of same-class pairs with ‖WᵀΔ‖² < τ, `diff_recall`: share of different-class pairs with ≥ τ;
- `balanced_accuracy`: their mean (0.5 is chance; plain accuracy is dominated by the 90% different-class pairs);
- the numerical rank and the nuclear norm of W.
"""
function evaluate_test(S, W)
    t0 = time()
    Xt, yt = load_fashion_mnist(S.folder; split=:test)
    Xt .*= S.x_scale
    A, r = metric_factor(W)
    test = all_pair_statistics(A * Xt, yt, S.P.tau, S.P.margin)
    return (; rank=r, nuclear_norm=sum(svdvals(W)), test, seconds=time() - t0)
end

"""
    setup_metric_learning(; folder=<project>/Fashion-MNIST, n_images=0, npairs=1_000_000, k=nothing, radius=20.0,
                          tau=1.0, margin=0.5, data_seed=0, eval_pairs=10_000)

Everything needed by the stochastic solvers, on the Fashion-MNIST training images (`n_images > 0` keeps a random
subset). The pixels are scaled so that the median squared distance of a pair is 1, which fixes the scale of `tau`
and `margin` (in units of the median squared distance). `k` is the number of columns of W (default d = 784).
`radius` is δ, the nuclear norm budget: a rank-r orthogonal projection has nuclear norm r.

`f` and the logged accuracy are evaluated on a fixed random subset of `eval_pairs` pairs (0: all pairs; a full pass
over 10⁶ pairs costs about 10¹² flops). `f_star` is unknown (`nothing`).

x0 is a random orthonormal frame of ⌊δ⌉ directions scaled to nuclear norm δ (x0 = 0 is a saddle: the gradient is 0).

Constants: ρ as in the header, R = 2δ, and G bounds a pair's subgradient 2‖Δ‖‖ΔᵀW‖: for same-class pairs
‖ΔᵀW‖ ≤ ‖Δ‖δ; a different-class pair is active only if ‖WᵀΔ‖² < τ + m, so there ‖ΔᵀW‖ ≤ min(‖Δ‖δ, √(τ + m)).
"""
function setup_metric_learning(; folder=joinpath(@__DIR__, "..", "Fashion-MNIST"), n_images=0, npairs=1_000_000,
                               k=nothing, radius=20.0, tau=1.0, margin=0.5, data_seed=0, eval_pairs=10_000)
    X, y = load_fashion_mnist(folder)
    rng = StableRNG(data_seed)
    if 0 < n_images < length(y)
        keep = sort!(randperm(rng, length(y))[1:n_images])
        X, y = X[:, keep], y[keep]
    end
    d, N = size(X)
    k = k === nothing ? d : k

    I = rand(rng, 1:N, npairs)
    J = rand(rng, 1:N, npairs)
    while true                                        # a pair needs two different images
        same = findall(I .== J)
        isempty(same) && break
        J[same] .= rand(rng, 1:N, length(same))
    end
    # scale so that the median squared distance of a pair is 1
    sample = 1:min(npairs, 20_000)
    med = sort!([sum(abs2, view(X, :, I[p]) .- view(X, :, J[p])) for p in sample])[div(length(sample), 2)]
    X ./= sqrt(med)

    sgn = [y[i] == y[j] ? 1.0 : -1.0 for (i, j) in zip(I, J)]
    P = MetricLearning(X, y, Int32.(I), Int32.(J), sgn, k, float(tau), float(margin))

    eval_idx = 0 < eval_pairs < npairs ? sort!(randperm(StableRNG(data_seed + 1), npairs)[1:eval_pairs]) : (1:npairs)
    f, grad_f! = metric_oracles(P; eval_idx=eval_idx)
    ws = PairWorkspace(d, k, 1024)
    acc(W) = pair_accuracy(P, W, eval_idx, ws)

    delta = float(radius)
    max_same, max_diff = pair_distance_maxima(P)
    G = max(2 * max_same^2 * delta, 2 * max_diff * min(max_diff * delta, sqrt(tau + margin)))
    rho = weak_convexity_modulus(P)
    R = 2 * delta
    lmo = FrankWolfe.NuclearNormBallLMO(delta)

    r0 = min(k, max(1, round(Int, delta)))
    Q = Matrix(qr(randn(rng, d, r0)).Q)[:, 1:r0]
    x0 = zeros(d, k)
    x0[:, 1:r0] .= (delta / r0) * (1 - 1e-9) .* Q
    return (; P, f, grad_f!, accuracy=acc, lmo, x0, radius=delta, rho, R, G, f_star=nothing, folder, x_scale=1 / sqrt(med))
end
