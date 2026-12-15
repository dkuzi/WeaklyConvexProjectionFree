# Final setup of the stochastic Frank-Wolfe baseline on low-rank metric learning (Fashion-MNIST, 10^6 pairs).
tuning = false                                     # true: seed 100, 30 minutes per run; false: final runs on seeds 0-4, 4 hours
time = tuning ? 1800 : 14400                       # seconds of solving
seeds = tuning ? [100] : [0, 1, 2, 3, 4]
sbatch_time = tuning ? ["--time=0-01:00:00"] : String[]     # a shorter limit than the script's 5 hours helps the queue
batch_sizes = [128, 1024, "full"]                  # numbers of pairs; "full" is all 10^6 pairs of the list
momentum = "exp"
steps = ["agnostic", "nonconvex"]                  # "nonconvex" is FrankWolfe.jl's default
println(length(steps) * length(batch_sizes) * length(seeds), " jobs")

for seed in seeds, batch_size in batch_sizes, step in steps
    name = "metric_stochastic_sfw_$(batch_size)_$(seed)_$(momentum)_$(step)"
    run(`sbatch --job-name=$name $sbatch_time sbatch_scripts/sbatch_metric_learning_stochastic_sfw.sh $time $seed $batch_size $momentum $step`)
end
