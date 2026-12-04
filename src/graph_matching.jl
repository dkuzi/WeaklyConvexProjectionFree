# Robust graph matching on QAPLIB data: one matrix M of an instance is taken as the graph B, and A is a randomly
# permuted copy of it with spurious entries. The problem itself is defined in graph_matching_synthetic.jl.
#
# Run from the project root:
#     julia --project=. src/graph_matching.jl [time_limit_in_seconds] [instance] [noise] [seed] [matrix] [mu]
#
#   instance: name of a file in qapdata/ without ".dat" (e.g. bur26a), or a path to a .dat file
#   noise:    share of entries of A replaced by random values
#   matrix:   which matrix of the instance to use, A or B
# e.g.  julia --project=. src/graph_matching.jl 3600 els19 0.05 0 A

include("graph_matching_synthetic.jl")      # problem definition; its own run block is not executed
using StableRNGs

const QAPDATA = joinpath(@__DIR__, "..", "qapdata")

instance_path(instance) = isfile(instance) ? instance : joinpath(QAPDATA, "$(instance).dat")

function read_qaplib(path)
    v = parse.(Float64, split(read(path, String)))
    n = Int(v[1])
    length(v) == 1 + 2n^2 || error("unexpected number of entries in $path")
    A = permutedims(reshape(v[2:n^2+1], n, n))       # the file lists matrices row by row
    B = permutedims(reshape(v[n^2+2:end], n, n))
    return A, B
end

function planted_instance(M; noise=0.05, seed=0)
    scale = maximum(abs, M)
    scale > 0 || error("the chosen matrix is zero")
    rng = StableRNG(seed); n = size(M, 1)
    B = M ./ scale                                    # scale entries to at most 1
    Pstar = Matrix{Float64}(I, n, n)[sortperm(rand(rng, n)), :]
    A = Pstar * B * Pstar'
    for i in eachindex(A)
        rand(rng) < noise && (A[i] = rand(rng))       # spurious entries
    end
    return GraphMatching(A, B; Pstar=Pstar)
end

"""
    setup_qaplib_matching(instance; matrix=:B, noise=0.05, seed=0, mu=DEFAULT_MU)

Same result as `setup_graph_matching`, for a planted matching of matrix `:A` or `:B` of a QAPLIB instance.
"""
function setup_qaplib_matching(instance; matrix=:B, noise=0.05, seed=0, mu=DEFAULT_MU)
    matrix in (:A, :B) || throw(ArgumentError("matrix must be :A or :B"))
    A, B = read_qaplib(instance_path(instance))
    return setup_graph_matching(planted_instance(matrix == :A ? A : B; noise=noise, seed=seed); mu=mu)
end

# ---------------------------------------------------------------------------------------------------
if abspath(PROGRAM_FILE) == @__FILE__
    time_limit = isempty(ARGS) ? 3600.0 : parse(Float64, ARGS[1])
    instance   = length(ARGS) < 2 ? "bur26a" : ARGS[2]
    noise      = length(ARGS) < 3 ? 0.05 : parse(Float64, ARGS[3])
    seed       = length(ARGS) < 4 ? 0 : parse(Int, ARGS[4])
    matrix     = length(ARGS) < 5 ? :B : Symbol(ARGS[5])

    mu         = length(ARGS) < 6 ? DEFAULT_MU : parse(Float64, ARGS[6])

    S = setup_qaplib_matching(instance; matrix=matrix, noise=noise, seed=seed, mu=mu)
    name = first(splitext(basename(instance)))
    println("instance=$name  matrix=$matrix  n=$(S.P.n)  noise=$noise  rho=$(S.rho)  R=$(S.R)  G=$(S.G)  f(x0)=$(S.f(S.x0))  f(Pstar)=$(S.f(S.P.Pstar))  mu=$mu")
    file = joinpath(@__DIR__, "..", "output", "graph_matching_qaplib_$(name)_$(matrix)_$(noise)_$(seed)_mu$(mu).csv")
    common = (time_limit=time_limit, inner_check_every=100, verbose=true,
              dist_to_solution=S.dist_to_solution, file_name=file)

    if S.f_star !== nothing     # exact instance: staged PPA on the primal gap
        x, history = proximal_point_staged(S.f, S.grad_f!, S.x0, S.rho, S.lmo, S.R, S.G;
                                           f_star=S.f_star, primal_tol=1e-2 * (S.f(S.x0) - S.f_lower), common...)
    else                        # unknown optimal value: PPA stopping on the step length
        # epsilon sets the inner accuracy σ = λε²/16 (λ = 1/(2ρ)). The default 1e-2 gives σ ≈ 1e-8, which is
        # out of reach, so choose epsilon such that σ is 2% of f(x0) - f_lower.
        epsilon = sqrt(16 * 0.02 * (S.f(S.x0) - S.f_lower) * 2 * S.rho)
        x, history = proximal_point(S.f, S.grad_f!, S.x0, S.rho, S.lmo, S.R, S.G; epsilon=epsilon, common...)
    end

    println("final f=$(S.f(x))  edge mismatch (rounded)=$(edge_mismatch(S.P, x))  accuracy=$(matching_accuracy(S.P, x))  outer iterations=$(length(history))")
end
