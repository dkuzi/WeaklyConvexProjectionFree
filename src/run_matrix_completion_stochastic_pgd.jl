time = 36000
fractions = [1.0]
seeds = [0, 1, 2, 3, 4]
alpha0s = [1, 10, 50, 100, 300]     # step factor of PGD, to be tuned per batch size; 1 is the baseline

for frac in fractions
    batch_sizes = [10, 100, 1000, 10000, "full"]     # numbers of ratings; the full dataset has 100836
    for seed in seeds
        for batch_size in batch_sizes, alpha0 in alpha0s
            run(`sbatch --job-name="matrix_completion_stochastic_pgd_$(frac)_$(batch_size)_$(seed)_a$(alpha0)" sbatch_scripts/sbatch_matrix_completion_stochastic_pgd.sh $time $frac $seed $batch_size $alpha0 true true`)
        end
    end
end
