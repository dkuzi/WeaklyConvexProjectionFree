# Final setup of the stochastic PGD on robust matrix completion (full dataset): AdaGrad step sizes.
tuning = false                                     # true: tuning on seed 100, 30 minutes per run; false: final runs on seeds 0-4, 10 hours
time = tuning ? 1800 : 36000                       # seconds of solving (10 hours for the final runs)
seeds = tuning ? [100] : [0, 1, 2, 3, 4]           # 100 is not one of the seeds of the final runs
sbatch_time = tuning ? ["--time=0-01:00:00"] : String[]     # the script's limit is 11 hours; a shorter one helps the queue
frac = 1.0
batch_sizes = [10000, "full"]                # numbers of ratings; the full dataset has 100836

# step alpha0 / √(Σ‖g_s‖²), alpha0 = length of the first step (the radius is about 4000). Earlier runs with the sqrt rule
# did best for alpha0 between 10 and 100.
alpha0s = [50.0, 100.0, 200.0]
rule = "adagrad"
println(length(alpha0s) * length(batch_sizes) * length(seeds), " jobs")

for seed in seeds, batch_size in batch_sizes, alpha0 in alpha0s
    name = "matrix_completion_stochastic_pgd_$(frac)_$(batch_size)_$(seed)_$(rule)_a$(alpha0)"
    run(`sbatch --job-name=$name $sbatch_time sbatch_scripts/sbatch_matrix_completion_stochastic_pgd.sh $time $frac $seed $batch_size $alpha0 true true $rule`)
end
