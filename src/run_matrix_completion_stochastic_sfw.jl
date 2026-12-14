time = 3600
fractions = [0.1, 0.3, 0.5, 0.7, 1.0]
seeds = [0, 1, 2, 3, 4]
momentum = "exp"          # FrankWolfe.jl's defaults are "none" and "nonconvex", which did not improve on x0
step = "agnostic"

for frac in fractions
    batch_sizes = frac != 1.0 ? [0.01, 0.1, 1] : [0.01, 0.05, 0.1, 0.5, 1]
    for seed in seeds
        for batch_size in batch_sizes
            run(`sbatch --job-name="matrix_completion_stochastic_sfw_$(frac)_$(batch_size)_$(seed)" sbatch_scripts/sbatch_matrix_completion_stochastic_sfw.sh $time $frac $seed $batch_size $momentum true true $step`)
        end
    end
end
