time = 3600
ns = [20, 50, 100, 200, 500]
noises = [0.0, 0.01, 0.05, 0.1]
seeds = [0, 50, 99]

for n in ns
    for noise in noises
        for seed in seeds
            run(`sbatch --job-name="graph_matching_pgd_$(n)_$(noise)_$(seed)_$(noise)" sbatch_scripts/sbatch_graph_matching_synthetic_pgd.sh $time $n $noise $seed 0.1`)
        end
    end
end
