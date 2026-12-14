time = 36000
fractions = [1.0]
seeds = [0, 1, 2, 3, 4]
bound = "batch"

for frac in fractions
    batch_sizes = [10, 100, 1000, 10000, "full"]     # numbers of ratings; the full dataset has 100836
    for seed in seeds
        for batch_size in batch_sizes
            run(`sbatch --job-name="matrix_completion_stochastic_$(frac)_$(batch_size)_$(seed)" sbatch_scripts/sbatch_matrix_completion_stochastic.sh $time $frac $seed $batch_size $bound true true`)
        end
    end
end
