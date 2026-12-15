time = 3600
fractions = [0.1, 0.3, 0.5, 0.7, 1.0]
seeds = [0, 1, 2, 3, 4]

for frac in fractions
    if frac !== 1.0
        batch_sizes = [0.01, 0.1, 1]
    else
        batch_sizes = [0.01, 0.05, 0.1, 0.5, 1]
    end
    for seed in seeds
        for batch_size in batch_sizes
            run(`sbatch --job-name="matrix_completion_$(frac)_$(batch_size)_$(seed)" sbatch_scripts/sbatch_matrix_completion.sh $time $frac $batch_size true true`)
        end
    end
end