using DelimitedFiles
using Plots
using LaTeXStrings

const OUTPUT_DIR = joinpath(@__DIR__, "..", "output")
const PLOT_DIR   = joinpath(OUTPUT_DIR, "plots")

# experiment grids, as in setup_blind_deconvolution.jl / setup_phase_retrieval.jl
# (subplot order: top-left, top-right, bottom-left, bottom-right)
const EXPERIMENTS = Dict(
    "blind_deconvolution" => [(10, 10, 30), (50, 50, 200), (100, 100, 400), (200, 200, 1000)],
    "phase_retrieval"     => [(10, 30), (50, 150), (100, 300), (250, 1000)],
)
const SEEDS = 0:4

# read one CSV into a Dict: column name => vector
function read_log(file)
    data, header = readdlm(file, ','; header=true)
    return Dict(String(h) => data[:, j] for (j, h) in enumerate(vec(header)))
end

"""
    create_plots(problem; x="outer", y="primal_gap", xlabel, ylabel, ylog=false, ystep=0.2, file_name)

One subplot per problem dimension in a 2x2 grid, one curve per random seed, with a single legend in the top-left subplot.
x-labels only on the bottom row, y-labels only on the left column.
The x-axis is logarithmic and shifted by 1 (x + 1), so the initial point (row 0) is shown at 10⁰;
the y-axis is linear with ticks every `ystep` (or logarithmic if `ylog=true`).
Reads `output/\$(problem)_\$(dims...)_\$(seed).csv` and saves the figure to `output/plots/\$(file_name)`.
"""
function create_plots(problem; x="outer", y="primal_gap",
                      xlabel="outer iterations", ylabel=L"$f(x_k) - f(x^*)$",
                      ylog=false, ystep=0.2,
                      file_name="$(problem)_$(y)$(ylog ? "_ylog" : "").svg")
    dims = EXPERIMENTS[problem]
    subplots = map(enumerate(dims)) do (k, dim)
        p = plot(xlabel=k > 2 ? xlabel : "",          # bottom row only
                 ylabel=isodd(k) ? ylabel : "",       # left column only
                 xscale=:log10, xformatter=:plain, yscale=ylog ? :log10 : :identity,
                 legend=k == 1 ? :topright : false,   # single legend, in the top-left subplot
                 guidefontsize=9)
        ymax = 0.0
        for (i, seed) in enumerate(SEEDS)
            file = joinpath(OUTPUT_DIR, "$(problem)_$(join(dim, "_"))_$(seed).csv")
            if !isfile(file)
                @warn "missing file, skipping" file
                continue
            end
            log = read_log(file)
            ymax = max(ymax, maximum(log[y]))
            xs = log[x] .+ 1                         # shift by 1 so the start row (x = 0) fits on the log x-axis
            keep = ylog ? log[y] .> 0 : trues(length(xs))   # log y-axis: drop exact zeros
            plot!(p, xs[keep], log[y][keep], label="seed $seed", linewidth=1.5, color=i)
        end
        if !ylog
            ytop = ystep * ceil(ymax / ystep)
            plot!(p, ylims=(0, ytop), yticks=0:ystep:ytop)
        end
        p
    end
    fig = plot(subplots..., layout=(2, 2), size=(1000, 700), margin=4Plots.mm)
    mkpath(PLOT_DIR)
    savefig(fig, joinpath(PLOT_DIR, file_name))
    return fig
end
