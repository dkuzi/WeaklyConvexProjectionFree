function schedule_phase_retrieval()
    
    # experiment parameters
    dimensions = [(10, 30), (50, 150), (100, 300), (250, 1000)]
    seeds = [0, 1, 2, 3, 4]

    for (d, m) in dimensions
        for seed in seeds
            run(`sbatch --job-name="phase_retrieval_$(d)_$(m)_$(seed)" sbatch_scripts/sbatch_phase_retrieval.sh $d $m $seed`)
        end
    end
end