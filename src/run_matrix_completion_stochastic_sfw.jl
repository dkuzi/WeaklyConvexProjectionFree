time = 36000
fractions = [1.0]
seeds = [0, 1, 2, 3, 4]
momenta = ["exp", "none"]          # "none" is FrankWolfe.jl's default
steps = ["agnostic", "nonconvex"]  # "nonconvex" is FrankWolfe.jl's default

for frac in fractions
    batch_sizes = [10, 100, 1000, 10000, "full"]     # numbers of ratings; the full dataset has 100836
    for seed in seeds
        for batch_size in batch_sizes, momentum in momenta, step in steps
            run(`sbatch --job-name="matrix_completion_stochastic_sfw_$(frac)_$(batch_size)_$(seed)_$(momentum)_$(step)" sbatch_scripts/sbatch_matrix_completion_stochastic_sfw.sh $time $frac $seed $batch_size $momentum true true $step`)
        end
    end
end
