# Tuning grid of the stochastic PGD on low-rank metric learning (Fashion-MNIST, 10^6 pairs).
tuning = true                                      # true: tuning on seed 100, 30 minutes per run; false: final runs on seeds 0-4, 4 hours
time = tuning ? 1800 : 14400                       # seconds of solving
seeds = tuning ? [100] : [0, 1, 2, 3, 4]           # 100 is not one of the seeds of the final runs
sbatch_time = tuning ? ["--time=0-01:00:00"] : String[]     # a shorter limit than the script's 5 hours helps the queue
batch_sizes = [128, 1024, 4096, 8192, "full"]      # numbers of pairs; "full" is all 10^6 pairs of the list

# step alpha0 / (gscale √t) ("sqrt") or alpha0 / √(Σ‖g_s‖²) ("adagrad"), alpha0 = length of the first step (the radius is 20);
# "strong" is 1/(ρ t) and has no alpha0
alpha0s = [1.0, 2.0, 5.0, 10.0]
variants = vcat([("sqrt", a) for a in alpha0s], [("adagrad", a) for a in alpha0s], [("strong", 1.0)])
println(length(variants) * length(batch_sizes) * length(seeds), " jobs")

for seed in seeds, batch_size in batch_sizes, (rule, alpha0) in variants
    name = "metric_stochastic_pgd_$(batch_size)_$(seed)_$(rule)_a$(alpha0)"
    run(`sbatch --job-name=$name $sbatch_time sbatch_scripts/sbatch_metric_learning_stochastic_pgd.sh $time $seed $batch_size $alpha0 rule=$rule`)
end
