time = 3600
fractions = [0.1, 0.3, 0.5]
seeds = [0, 1, 2]

for frac in fractions
    for seed in seeds
        run(`sbatch --job-name="matrix_completion_$(frac)_$(seed)" sbatch_scripts/sbatch_matrix_completion.sh $time $frac $seed`)
    end
end