# Tuning grid of asgari_stochastic alone on low-rank metric learning (Fashion-MNIST, 10^6 pairs): G x mu_rel x batch size.
time = 1800                                        # seconds of solving; the sbatch script's limit is 1 hour
seeds = [100]
batch_sizes = [128, 1024, 4096, 8192, "full"]      # numbers of pairs; "full" is all 10^6 pairs of the list

Gs      = [10, 20, 50, nothing]                    # nothing: the computed (rigorous) bound
mu_rels = [0.5, 0.7, 1.0, 1.5, 2.0]                # μ = mu_rel * ρ

# Blocks get long when G is small (many LMO calls) or the batch is full (about 10 s per gradient): check more often, or
# the run would have only a few rows and the best point would be chosen among few candidates.
check(G, batch_size) = batch_size == "full" ? 10 : G === nothing ? 100 : G <= 20 ? 20 : 50
options(G, mu_rel, batch_size) = vcat(G === nothing ? String[] : ["G=$G"],
                                      ["mu_rel=$mu_rel", "check=$(check(G, batch_size))"])
println(length(Gs) * length(mu_rels) * length(batch_sizes) * length(seeds), " jobs")

for seed in seeds, batch_size in batch_sizes, G in Gs, mu_rel in mu_rels
    name = "metric_asgari_$(batch_size)_$(seed)_G$(G === nothing ? "batch" : G)_mu$(mu_rel)"
    run(`sbatch --job-name=$name sbatch_scripts/sbatch_metric_learning_asgari.sh $time $seed $batch_size $(options(G, mu_rel, batch_size))`)
end
