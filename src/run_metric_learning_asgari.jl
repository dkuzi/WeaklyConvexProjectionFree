# Full experiments of asgari_stochastic alone on low-rank metric learning (Fashion-MNIST, 10^6 pairs).
time = 7200                                        # seconds of solving (2 hours); the sbatch script's limit is 3 hours
seeds = [0, 1, 2, 3, 4]
batch_sizes = [128, 1024, "full"]                  # numbers of pairs; "full" is all 10^6 pairs of the list

Gs      = [5, nothing]                              # nothing: the computed (rigorous) bound, "batch" in the job names
mu_rels = [0.01, 0.1, 1.0]                        # μ = mu_rel * ρ

# The number of blocks in 2 hours ranges from a few hundred to about a million over this grid, so the check interval is
# set per job for about 1000 rows per run (a check costs about 0.1 s: about 1% of the time). Rough estimate from the
# local timings: block t costs a gradient and max(1, c t) LMO calls of 3 ms, c = (μR/G)², μR ≈ 24.3 mu_rel.
function check(G, mu_rel, batch_size)
    gradient = batch_size == "full" ? 10.0 : batch_size == 128 ? 0.0012 : 0.0115          # seconds
    c = (24.3 * mu_rel / (G === nothing ? 125 : G))^2
    blocks = min(time / (gradient + 0.003), sqrt(2 * time / (0.003 * c)))
    return max(1, round(Int, blocks / 1000))
end
options(G, mu_rel, batch_size) = vcat(G === nothing ? String[] : ["G=$G"],
                                      ["mu_rel=$mu_rel", "check=$(check(G, mu_rel, batch_size))"])
println(length(Gs) * length(mu_rels) * length(batch_sizes) * length(seeds), " jobs")

for seed in seeds, batch_size in batch_sizes, G in Gs, mu_rel in mu_rels
    name = "metric_asgari_$(batch_size)_$(seed)_G$(G === nothing ? "batch" : G)_mu$(mu_rel)"
    run(`sbatch --job-name=$name sbatch_scripts/sbatch_metric_learning_asgari.sh $time $seed $batch_size $(options(G, mu_rel, batch_size))`)
end
