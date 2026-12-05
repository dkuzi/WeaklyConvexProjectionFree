# Graph matching on the C. elegans connectomes (279 neurons): match a connectome B to a copy A of it whose neurons
# have been relabelled by one of the shuffles shipped with the data. Uses the penalized formulation of
# graph_matching_synthetic.jl, min ‖A P - P B‖₁ - μ‖P‖².
#
# Run from the project root:
#     julia --project=. src/graph_matching_celegans.jl [time_limit] [graph] [k] [method] [mu] [start]
#
#   graph:  chem (chemical synapses, directed) or gap (gap junctions, symmetric)
#   k:      number of the shuffle, elegans/txt_files/perm/perm_k.txt  (1 to 1000)
#   method: ppa (default) or pgd
#   start:  vertex (default) or barycenter
# e.g.  julia --project=. src/graph_matching_celegans.jl 3600 chem 1 pgd 0.1 barycenter

include("graph_matching_quadratic.jl")    # problem definitions and run_ppa / run_pgd; run blocks are skipped
using DelimitedFiles

const ELEGANS = joinpath(@__DIR__, "..", "elegans", "txt_files")

"""
    celegans_instance(graph=:chem, k=1)

B is the weighted adjacency matrix (synapse counts, scaled to at most 1) of the chosen connectome and
A = Pstar B Pstarᵀ with Pstar given by shuffle `k`, so the instance is exact (no noise).
"""
function celegans_instance(graph=:chem, k=1)
    graph in (:chem, :gap) || throw(ArgumentError("graph must be :chem or :gap"))
    M = readdlm(joinpath(ELEGANS, graph == :chem ? "Achem.txt" : "Agap.txt"))
    p = Int.(vec(readdlm(joinpath(ELEGANS, "perm", "perm_$(k).txt"))))
    B = M ./ maximum(M)
    Pstar = Matrix{Float64}(I, size(B)...)[p, :]
    return GraphMatching(B[p, p], B; Pstar=Pstar)       # B[p, p] = Pstar B Pstarᵀ
end

# ---------------------------------------------------------------------------------------------------
if abspath(PROGRAM_FILE) == @__FILE__
    time_limit = isempty(ARGS) ? 3600.0 : parse(Float64, ARGS[1])
    graph      = length(ARGS) < 2 ? :chem : Symbol(ARGS[2])
    k          = length(ARGS) < 3 ? 1 : parse(Int, ARGS[3])
    method     = length(ARGS) < 4 ? "ppa" : ARGS[4]
    mu         = length(ARGS) < 5 ? DEFAULT_MU : parse(Float64, ARGS[5])
    start      = length(ARGS) < 6 ? "vertex" : ARGS[6]
    method in ("ppa", "pgd") || error("method must be ppa or pgd")
    start in ("vertex", "barycenter") || error("start must be vertex or barycenter")

    S = setup_graph_matching(celegans_instance(graph, k); mu=mu)
    n = S.P.n
    start == "barycenter" && (S = merge(S, (; x0=fill(1 / n, n, n))))
    println("graph=$graph  shuffle=$k  n=$n  mu=$mu  start=$start  rho=$(S.rho)  G=$(S.G)  f(x0)=$(S.f(S.x0))  f_star=$(S.f_star)")
    file = joinpath(@__DIR__, "..", "output", "graph_matching_celegans_$(method)_$(graph)_$(k)_$(start)_mu$(mu).csv")

    x = method == "ppa" ? run_ppa(S, time_limit, file; verbose=true) :
                          run_pgd(S, time_limit, file; verbose=true, log_every=100)
    println("final f=$(S.f(x))  edge mismatch (rounded)=$(edge_mismatch(S.P, x))  accuracy=$(matching_accuracy(S.P, x))")
end
