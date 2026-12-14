time = 36000
fractions = [1.0]
seeds = [0, 1, 2, 3, 4]
momentum = "exp"          # FrankWolfe.jl's defaults are "none" and "nonconvex", which did not improve on x0
step = "agnostic"

for frac in fractions
    batch_sizes = [10, 100, 1000, 10000, "full"]     # numbers of ratings; the full dataset has 100836
    for seed in seeds
        for batch_size in batch_sizes
            run(`sbatch --job-name="matrix_completion_stochastic_sfw_$(frac)_$(batch_size)_$(seed)" sbatch_scripts/sbatch_matrix_completion_stochastic_sfw.sh $time $frac $seed $batch_size $momentum true true $step`)
        end
    end
end
