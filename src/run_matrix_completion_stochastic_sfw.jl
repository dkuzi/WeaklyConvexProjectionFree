# Stochastic Frank-Wolfe baseline on robust matrix completion (full dataset). No tuning: exp momentum with the agnostic
# step 2/(t+2) was the best choice in earlier runs, so this is always the final setup.
tuning = false
time = tuning ? 1800 : 14400                       # seconds of solving
seeds = tuning ? [100] : [0, 1, 2, 3, 4]
sbatch_time = tuning ? ["--time=0-01:00:00"] : String[]
frac = 1.0
batch_sizes = [1000, 10000, "full"]                # numbers of ratings; the full dataset has 100836
momentum = "exp"
step = "agnostic"
println(length(batch_sizes) * length(seeds), " jobs")

for seed in seeds, batch_size in batch_sizes
    name = "matrix_completion_stochastic_sfw_$(frac)_$(batch_size)_$(seed)_$(momentum)_$(step)"
    run(`sbatch --job-name=$name $sbatch_time sbatch_scripts/sbatch_matrix_completion_stochastic_sfw.sh $time $frac $seed $batch_size $momentum true true $step`)
end
