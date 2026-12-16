# Tuning grid of asgari_stochastic alone on robust matrix completion (full dataset): G x mu_rel x batch size.
time = 3600                                        # seconds of solving; the sbatch script's limit is 2 hours
seeds = [100]
frac = 1.0
batch_sizes = [1000, 10000, "full"]                # numbers of ratings; the full dataset has 100836

Gs     = [100, 200, "batch"]                       # "batch": the computed bound of the batch gradients
mu_rels = [0.7, 1.0, 1.5, 2.0, 2.5]                # μ = mu_rel * ρ
println(length(Gs) * length(mu_rels) * length(batch_sizes) * length(seeds), " jobs")

for seed in seeds, batch_size in batch_sizes, G in Gs, mu_rel in mu_rels
    name = "matrix_completion_asgari_$(frac)_$(batch_size)_$(seed)_G$(G)_mu$(mu_rel)"
    run(`sbatch --job-name=$name sbatch_scripts/sbatch_matrix_completion_asgari.sh $time $frac $seed $batch_size $G true true $mu_rel`)
end
