function schedule_blind_deconvolution()
    dimensions = [(10, 10, 30), (50, 50, 200), (100, 100, 400), (200, 200, 1000)]
    seeds = [0, 1, 2, 3, 4]
    for (d1, d2, m) in dimensions
        for seed in seeds
            run(`sbatch --job-name="blind_deconvolution_$(d1)_$(d2)_$(m)_$(seed)" sbatch_scripts/sbatch_blind_deconvolution.sh $d1 $d2 $m $seed`)
        end
    end
end