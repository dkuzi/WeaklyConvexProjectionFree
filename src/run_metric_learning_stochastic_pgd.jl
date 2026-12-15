# Final setup of the stochastic PGD on low-rank metric learning (Fashion-MNIST, 10^6 pairs).
tuning = false                                     # true: seed 100, 30 minutes per run; false: final runs on seeds 0-4, 4 hours
time = tuning ? 1800 : 14400                       # seconds of solving
seeds = tuning ? [100] : [0, 1, 2, 3, 4]
sbatch_time = tuning ? ["--time=0-01:00:00"] : String[]     # a shorter limit than the script's 5 hours helps the queue
batch_sizes = [128, 1024, "full"]                  # numbers of pairs; "full" is all 10^6 pairs of the list

# AdaGrad step alpha0 / √(Σ‖g_s‖²); alpha0 = length of the first step (the radius is 20)
alpha0s = [5.0, 10.0]
rule = "adagrad"
println(length(alpha0s) * length(batch_sizes) * length(seeds), " jobs")

for seed in seeds, batch_size in batch_sizes, alpha0 in alpha0s
    name = "metric_stochastic_pgd_$(batch_size)_$(seed)_$(rule)_a$(alpha0)"
    run(`sbatch --job-name=$name $sbatch_time sbatch_scripts/sbatch_metric_learning_stochastic_pgd.sh $time $seed $batch_size $alpha0 rule=$rule`)
end
