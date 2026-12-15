# Final setup of the stochastic PPA on robust matrix completion (full dataset): lambda x inner_iters, G fixed to the
# computed batch bound.
tuning = false                                     # true: tuning on seed 100, 30 minutes per run; false: final runs on seeds 0-4, 10 hours
time = tuning ? 1800 : 36000                       # seconds of solving (10 hours for the final runs)
seeds = tuning ? [100] : [0, 1, 2, 3, 4]           # 100 is not one of the seeds of the final runs
sbatch_time = tuning ? ["--time=0-01:00:00"] : String[]     # the script's limit is 11 hours; a shorter one helps the queue
frac = 1.0
batch_sizes = [10000, "full"]                # numbers of ratings; the full dataset has 100836
bound = "batch"                                    # G: the computed worst-case bound of the batch gradients

lambdas = [1.0, 1.5, 1.9]                          # relative to 1/(2ρ); 1.0 is the default
inners  = [500, 1000, 1500, 0]                     # blocks per stage; 0 is the scheduled number
configs = vec([(l, i) for l in lambdas, i in inners])
println(length(configs) * length(batch_sizes) * length(seeds), " jobs")

for seed in seeds, batch_size in batch_sizes, (lambda, inner) in configs
    name = "matrix_completion_stochastic_$(frac)_$(batch_size)_$(seed)_$(bound)_l$(lambda)_i$(inner)"
    run(`sbatch --job-name=$name $sbatch_time sbatch_scripts/sbatch_matrix_completion_stochastic.sh $time $frac $seed $batch_size $bound true true $lambda $inner`)
end
