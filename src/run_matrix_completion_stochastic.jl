time = 3600
fractions = [0.1, 0.3, 0.5, 0.7, 1.0]
seeds = [0, 1, 2, 3, 4]
bound = "batch"

for frac in fractions
    batch_sizes = frac != 1.0 ? [0.01, 0.1, 1] : [0.01, 0.05, 0.1, 0.5, 1]
    for seed in seeds
        for batch_size in batch_sizes
            run(`sbatch --job-name="matrix_completion_stochastic_$(frac)_$(batch_size)_$(seed)" sbatch_scripts/sbatch_matrix_completion_stochastic.sh $time $frac $seed $batch_size $bound true true`)
        end
    end
end
