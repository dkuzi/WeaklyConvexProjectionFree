# Tuning grid of the stochastic PPA on robust matrix completion (full dataset).
tuning = true                                      # true: tuning on seed 100, 30 minutes per run; false: final runs on seeds 0-4, 4 hours
time = tuning ? 1800 : 14400                       # seconds of solving
seeds = tuning ? [100] : [0, 1, 2, 3, 4]           # 100 is not one of the seeds of the final runs
sbatch_time = tuning ? ["--time=0-01:00:00"] : String[]     # a shorter limit than the script's 5 hours helps the queue
frac = 1.0
batch_sizes = [128, 1024, 4096, 8192, "full"]      # numbers of ratings; the full dataset has 100836

# G of the schedule: "batch" is the computed worst-case bound (the default). The heuristic values are fractions of it:
# on matrix completion the computed bound is tight (the observed batch gradient norm at x0 is about 0.73 of it), so
# absolute values like 1 to 10 would be orders of magnitude too small.
bounds  = ["batch", "batchx0.5", "batchx0.2", "batchx0.1", "batchx0.05"]
lambdas = [0.1, 0.5, 1.0, 1.5, 1.9]                # relative to 1/(2ρ); 1.0 is the default
inners  = [0, 3, 10, 20, 50]                       # blocks per stage; 0 is the scheduled number
mode = :one_at_a_time                              # each setting varied alone around the default; :grid takes all 125 combinations

configs = mode == :grid ? vec([(b, l, i) for b in bounds, l in lambdas, i in inners]) :
          unique(vcat([(bounds[1], 1.0, 0)], [(b, 1.0, 0) for b in bounds], [(bounds[1], l, 0) for l in lambdas],
                      [(bounds[1], 1.0, i) for i in inners]))
println(length(configs) * length(batch_sizes) * length(seeds), " jobs")

for seed in seeds, batch_size in batch_sizes, (bound, lambda, inner) in configs
    name = "matrix_completion_stochastic_$(frac)_$(batch_size)_$(seed)_$(bound)_l$(lambda)_i$(inner)"
    run(`sbatch --job-name=$name $sbatch_time sbatch_scripts/sbatch_matrix_completion_stochastic.sh $time $frac $seed $batch_size $bound true true $lambda $inner`)
end
