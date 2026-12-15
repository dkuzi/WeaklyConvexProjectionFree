#!/usr/bin/bash

# Define, how many nodes you need. Here, we ask for 1 node.
# Each node has 16 or 20 CPU cores.
#SBATCH --nodes=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=32G
# You can further define the number of tasks with --ntasks-per-*
# See "man sbatch" for details. e.g. --ntasks=4 will ask for 4 cpus.

# Define, how long the job will run in real time. This is a hard cap meaning
# that if the job runs longer than what is written here, it will be
# force-stopped by the server. If you make the expected time too long, it will
# take longer for the job to start. Here, we say the job will take 5 minutes.
#              d-hh:mm:ss
#SBATCH --time=0-11:00:00

# Define the partition on which the job shall run. May be omitted.
# How much memory you need.
#SBATCH --partition=big  # Specify the desired partition, e.g. gpu, cpu or big (GPU is reserved for ML stuff)
## We want to run on htc-cmp[101-148]
#SBATCH --constraint="Gold6338"

#SBATCH --output=/home/htc/dkuzinow/SCRATCH/matrix_completion/%x_%j.out


# Turn on mail notification. There are many possible self-explaining values:
# NONE, BEGIN, END, FAIL, ALL (including all aforementioned)
# For more values, check "man sbatch"
#SBATCH --mail-type=FAIL

julia --project src/matrix_completion_stochastic_pgd.jl $1 $2 $3 $4 $5 $6 $7 $8
