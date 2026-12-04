time = 36000
ns = [20, 50, 100, 150, 200]
noises = [0.0]
seeds = [0, 50, 99]

for n in ns
    for noise in noises
        for seed in seeds
            run(`sbatch --job-name="graph_matching_synthetic_$(n)_$(seed)" sbatch_scripts/sbatch_graph_matching.sh $time $n $noise $seed B`)
        end
    end
end
