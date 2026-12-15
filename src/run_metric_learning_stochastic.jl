# Final setup of the stochastic PPA on low-rank metric learning (Fashion-MNIST, 10^6 pairs).
tuning = false                                     # true: seed 100, 30 minutes per run; false: final runs on seeds 0-4, 4 hours
time = tuning ? 1800 : 14400                       # seconds of solving
seeds = tuning ? [100] : [0, 1, 2, 3, 4]
sbatch_time = tuning ? ["--time=0-01:00:00"] : String[]     # a shorter limit than the script's 5 hours helps the queue
batch_sizes = [128, 1024, "full"]                  # numbers of pairs; "full" is all 10^6 pairs of the list

lambdas = [1.0, 1.5, 1.9]                               # relative to 1/(2ρ); G is always the computed bound
inners  = [3, 0]                                   # blocks per stage; 0 is the scheduled number
configs = vec([(l, i) for l in lambdas, i in inners])

# with a few blocks per stage a check at every stage end would cost more than the stage: check about every 100 blocks
check_stages(inner) = inner == 0 ? 1 : max(1, round(Int, 100 / inner))
options(l, i) = vcat(l == 1.0 ? String[] : ["lambda=$l"],
                     i == 0 ? String[] : ["inner_iters=$i", "check_stages=$(check_stages(i))"])
println(length(configs) * length(batch_sizes) * length(seeds), " jobs")

for seed in seeds, batch_size in batch_sizes, (l, i) in configs
    name = "metric_stochastic_$(batch_size)_$(seed)_Gc_l$(l)_i$(i)"
    run(`sbatch --job-name=$name $sbatch_time sbatch_scripts/sbatch_metric_learning_stochastic.sh $time $seed $batch_size $(options(l, i))`)
end
