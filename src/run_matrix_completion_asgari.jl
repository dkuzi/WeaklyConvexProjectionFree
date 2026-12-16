# Full experiments of asgari_stochastic alone on robust matrix completion (full dataset).
time = 36000                                       # seconds of solving (10 hours); the sbatch script's limit is 11 hours
seeds = [0, 1, 2, 3, 4]
frac = 1.0
batch_sizes = [10000, "full"]                      # numbers of ratings; the full dataset has 100836

G = "batch"                                        # the computed bound of the batch gradients
mu_rels = [1.0, 1.5, 2.0]                          # μ = mu_rel * ρ
println(length(mu_rels) * length(batch_sizes) * length(seeds), " jobs")

for seed in seeds, batch_size in batch_sizes, mu_rel in mu_rels
    name = "matrix_completion_asgari_$(frac)_$(batch_size)_$(seed)_G$(G)_mu$(mu_rel)"
    run(`sbatch --job-name=$name sbatch_scripts/sbatch_matrix_completion_asgari.sh $time $frac $seed $batch_size $G true true $mu_rel`)
end
