time = 3600
frac = 1.0
seed = 100                             # not one of the seeds of the final runs, so no output files are overwritten
batch_sizes = [100, 10000, "full"]     # numbers of ratings; the full dataset has 100836
alpha0s = [1, 10, 50, 100, 300]        # step factor of PGD; 1 is the baseline

for batch_size in batch_sizes, alpha0 in alpha0s
    run(`sbatch --job-name="matrix_completion_stochastic_pgd_tune_$(batch_size)_a$(alpha0)" --time=0-02:00:00 sbatch_scripts/sbatch_matrix_completion_stochastic_pgd.sh $time $frac $seed $batch_size $alpha0 true true`)
end
