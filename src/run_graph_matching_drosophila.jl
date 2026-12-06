time = 3600
celltypes = ["PN", "LN", "pre-DN-VNC", "all"]
seeds = [0, 50, 99]
methods = ["ppa", "pgd"]
mu = 0.1
start = "vertex"

for celltype in celltypes
    for seed in seeds
        for method in methods
            run(`sbatch --job-name="drosophila_$(method)_$(celltype)_$(seed)" sbatch_scripts/sbatch_graph_matching_drosophila.sh $time $celltype $seed $method $mu $start`)
        end
    end
end
