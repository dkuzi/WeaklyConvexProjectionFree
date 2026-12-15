# Tuning grid of the stochastic PPA on low-rank metric learning (Fashion-MNIST, 10^6 pairs).
tuning = true                                      # true: tuning on seed 100, 30 minutes per run; false: final runs on seeds 0-4, 4 hours
time = tuning ? 1800 : 14400                       # seconds of solving
seeds = tuning ? [100] : [0, 1, 2, 3, 4]           # 100 is not one of the seeds of the final runs
sbatch_time = tuning ? ["--time=0-01:00:00"] : String[]     # a shorter limit than the script's 5 hours helps the queue
batch_sizes = [128, 1024, 4096, 8192, "full"]      # numbers of pairs; "full" is all 10^6 pairs of the list

Gs      = [nothing, 1, 2, 5, 10]                   # nothing: the computed (rigorous) bound, the default; the others are heuristic
lambdas = [0.1, 0.5, 1.0, 1.5, 1.9]                # relative to 1/(2ρ); 1.0 is the default
inners  = [0, 3, 10, 20, 50]                       # blocks per stage; 0 is the scheduled number
mode = :one_at_a_time                              # each setting varied alone around the default; :grid takes all 125 combinations

configs = mode == :grid ? vec([(g, l, i) for g in Gs, l in lambdas, i in inners]) :
          unique(vcat([(Gs[1], 1.0, 0)], [(g, 1.0, 0) for g in Gs], [(Gs[1], l, 0) for l in lambdas],
                      [(Gs[1], 1.0, i) for i in inners]))

# with a few blocks per stage a check at every stage end would cost more than the stage: check about every 100 blocks
check_stages(inner) = inner == 0 ? 1 : max(1, round(Int, 100 / inner))
options(g, l, i) = vcat(g === nothing ? String[] : ["G=$g"], l == 1.0 ? String[] : ["lambda=$l"],
                        i == 0 ? String[] : ["inner_iters=$i", "check_stages=$(check_stages(i))"])
println(length(configs) * length(batch_sizes) * length(seeds), " jobs")

for seed in seeds, batch_size in batch_sizes, (g, l, i) in configs
    name = "metric_stochastic_$(batch_size)_$(seed)_G$(g === nothing ? "c" : g)_l$(l)_i$(i)"
    run(`sbatch --job-name=$name $sbatch_time sbatch_scripts/sbatch_metric_learning_stochastic.sh $time $seed $batch_size $(options(g, l, i))`)
end
