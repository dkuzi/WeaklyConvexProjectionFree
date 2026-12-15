# Tuning grid of the stochastic PGD on robust matrix completion (full dataset).
tuning = true                                      # true: tuning on seed 100, 30 minutes per run; false: final runs on seeds 0-4, 4 hours
time = tuning ? 1800 : 14400                       # seconds of solving
seeds = tuning ? [100] : [0, 1, 2, 3, 4]           # 100 is not one of the seeds of the final runs
sbatch_time = tuning ? ["--time=0-01:00:00"] : String[]     # a shorter limit than the script's 5 hours helps the queue
frac = 1.0
batch_sizes = [128, 1024, 4096, 8192, "full"]      # numbers of ratings; the full dataset has 100836

# step size alpha0 / (‖g(x0)‖ √t) ("sqrt") or alpha0 / √(Σ‖g_s‖²) ("adagrad"), alpha0 = length of the first step;
# "strong" is 1/(ρ t) and has no alpha0. The values are the ones chosen for this problem (radius about 4000).
alpha0s = [1, 10, 50, 100, 300]
variants = vcat([("sqrt", a) for a in alpha0s], [("adagrad", a) for a in alpha0s], [("strong", 1)])
println(length(variants) * length(batch_sizes) * length(seeds), " jobs")

for seed in seeds, batch_size in batch_sizes, (rule, alpha0) in variants
    name = "matrix_completion_stochastic_pgd_$(frac)_$(batch_size)_$(seed)_$(rule)_a$(alpha0)"
    run(`sbatch --job-name=$name $sbatch_time sbatch_scripts/sbatch_matrix_completion_stochastic_pgd.sh $time $frac $seed $batch_size $alpha0 true true $rule`)
end
