# Stochastic Frank-Wolfe baseline on robust matrix completion (full dataset), as a reference: exp momentum with both steps.
tuning = false
time = tuning ? 1800 : 36000                       # seconds of solving (10 hours for the final runs)
seeds = tuning ? [100] : [0, 1, 2, 3, 4]
sbatch_time = tuning ? ["--time=0-01:00:00"] : String[]     # the script's limit is 11 hours
frac = 1.0
batch_sizes = [10000, "full"]                      # numbers of ratings; the full dataset has 100836
momentum = "exp"
steps = ["agnostic", "nonconvex"]
println(length(steps) * length(batch_sizes) * length(seeds), " jobs")

for seed in seeds, batch_size in batch_sizes, step in steps
    name = "matrix_completion_stochastic_sfw_$(frac)_$(batch_size)_$(seed)_$(momentum)_$(step)"
    run(`sbatch --job-name=$name $sbatch_time sbatch_scripts/sbatch_matrix_completion_stochastic_sfw.sh $time $frac $seed $batch_size $momentum true true $step`)
end
