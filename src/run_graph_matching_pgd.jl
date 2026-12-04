time = 36000
instances = ["bur26a", "esc64a", "lipa50a", "sko100a", "tho150"] 
noises = [0.0]
seeds = [0, 50, 99]

for instance in instances
    for noise in noises
        for seed in seeds
            run(`sbatch --job-name="graph_matching_pgd_$(instance)_$(noise)_$(seed)" sbatch_scripts/sbatch_graph_matching_pgd.sh $time $instance $noise $seed B`)
        end
    end
end
