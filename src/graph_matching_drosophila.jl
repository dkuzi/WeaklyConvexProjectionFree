# Graph matching on the larval Drosophila connectome (Winding et al. 2023): match the wiring among left-hemisphere
# neurons to the wiring among their right-hemisphere counterparts. The left-right pairs of annotations.csv serve as
# the reference matching. Uses the penalized formulation of graph_matching_synthetic.jl, min ‖A P - P B‖₁ - μ‖P‖².
# The reference is not an exact fit, so the optimal value is unknown.
#
# Run from the project root:
#     julia --project=. src/graph_matching_drosophila.jl [time_limit] [celltype] [seed] [method] [mu] [start]
#
#   celltype: a cell type of annotations.csv, e.g. KC (23 pairs), LN (54), PN (103), pre-DN-VNC (238), or all (1235)
#   seed:     of the random relabelling that hides the pairing
#   method:   ppa (default) or pgd
#   start:    vertex (default) or barycenter
# e.g.  julia --project=. src/graph_matching_drosophila.jl 3600 PN 0 pgd 0.1 barycenter

include("graph_matching_quadratic.jl")    # problem definitions and run_ppa / run_pgd; run blocks are skipped
using DelimitedFiles

const DROSOPHILA = joinpath(@__DIR__, "..", "larval_drosophila")

"""
    drosophila_instance(celltype="LN"; seed=0, dir=DROSOPHILA)

B is the weighted, directed network among the right neurons of the chosen cell type. A is the network among the
left neurons, relabelled at random, so that `Pstar` (the annotated pairing) is not the identity, which is the
starting point. Synapse counts of both sides are divided by their common maximum. Only pairs with both neurons in
the connectivity matrix are used; connections to neurons outside the chosen cell type are dropped.
"""
function drosophila_instance(celltype="LN"; seed=0, dir=DROSOPHILA)
    x = readdlm(joinpath(dir, "all-all_connectivity_matrix.csv"), ',')    # row and column headers are neuron IDs
    Int.(x[2:end, 1]) == Int.(x[1, 2:end]) || error("rows and columns are ordered differently")
    index = Dict(Int(id) => i for (i, id) in enumerate(x[2:end, 1]))
    M = Float64.(x[2:end, 2:end])

    a = readdlm(joinpath(dir, "annotations.csv"), ','; header=true)[1]    # left_id, right_id, celltype, ...
    rows = [i for i in axes(a, 1) if a[i, 1] isa Number && a[i, 2] isa Number &&      # skips "no pair"
            haskey(index, Int(a[i, 1])) && haskey(index, Int(a[i, 2])) &&
            (celltype == "all" || a[i, 3] == celltype)]
    isempty(rows) && error("no pairs of cell type \"$celltype\"; available: all, $(join(unique(a[:, 3]), ", "))")
    L = [index[Int(a[i, 1])] for i in rows]
    R = [index[Int(a[i, 2])] for i in rows]

    left, right = M[L, L], M[R, R]
    s = max(maximum(left), maximum(right))
    left ./= s
    right ./= s

    n = length(rows)
    q = sortperm(rand(StableRNG(seed), n))
    Pstar = Matrix{Float64}(I, n, n)[q, :]
    return GraphMatching(left[q, q], right; Pstar=Pstar)          # left[q, q] ≈ Pstar right Pstarᵀ
end

# ---------------------------------------------------------------------------------------------------
if abspath(PROGRAM_FILE) == @__FILE__
    time_limit = isempty(ARGS) ? 3600.0 : parse(Float64, ARGS[1])
    celltype   = length(ARGS) < 2 ? "LN" : ARGS[2]
    seed       = length(ARGS) < 3 ? 0 : parse(Int, ARGS[3])
    method     = length(ARGS) < 4 ? "ppa" : ARGS[4]
    mu         = length(ARGS) < 5 ? DEFAULT_MU : parse(Float64, ARGS[5])
    start      = length(ARGS) < 6 ? "vertex" : ARGS[6]
    method in ("ppa", "pgd") || error("method must be ppa or pgd")
    start in ("vertex", "barycenter") || error("start must be vertex or barycenter")

    S = setup_graph_matching(drosophila_instance(celltype; seed=seed); mu=mu)
    n = S.P.n
    start == "barycenter" && (S = merge(S, (; x0=fill(1 / n, n, n))))
    reference = edge_mismatch(S.P, S.P.Pstar)       # ‖A - Pstar B Pstarᵀ‖₁ of the annotated pairing
    println("celltype=$celltype  seed=$seed  n=$n  mu=$mu  start=$start  rho=$(S.rho)  G=$(S.G)  f(x0)=$(S.f(S.x0))  f(Pstar)=$(S.f(S.P.Pstar))")
    file = joinpath(@__DIR__, "..", "output", "graph_matching_drosophila_$(method)_$(celltype)_$(seed)_$(start)_mu$(mu).csv")

    x = method == "ppa" ? run_ppa(S, time_limit, file; verbose=true) :
                          run_pgd(S, time_limit, file; verbose=true, log_every=100)
    mismatch = edge_mismatch(S.P, x)
    println("final f=$(S.f(x))  edge mismatch (rounded)=$mismatch  reference=$reference  ratio=$(mismatch / reference)  accuracy=$(matching_accuracy(S.P, x))")
end
