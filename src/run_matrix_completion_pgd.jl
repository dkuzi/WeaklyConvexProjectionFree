time = 36000
fractions = [0.01, 0.1, 0.3, 0.5, 1.0]
seeds = [0, 50, 99]

for frac in fractions
    for seed in seeds
        run(`sbatch --job-name="matrix_completion_pgd_$(frac)_$(seed)" sbatch_scripts/sbatch_matrix_completion_pgd.sh $time $frac $seed true true`)
    end
end
