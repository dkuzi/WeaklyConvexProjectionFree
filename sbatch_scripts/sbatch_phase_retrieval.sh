#!/usr/bin/bash

# Give your job a name, so you can recognize it in the queue overview
#SBATCH --job-name=FrankWolfeBench

# Define, how many nodes you need. Here, we ask for 1 node.
# Each node has 16 or 20 CPU cores.
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
# You can further define the number of tasks with --ntasks-per-*
# See "man sbatch" for details. e.g. --ntasks=4 will ask for 4 cpus.

# Define, how long the job will run in real time. This is a hard cap meaning
# that if the job runs longer than what is written here, it will be
# force-stopped by the server. If you make the expected time too long, it will
# take longer for the job to start. Here, we say the job will take 5 minutes.
#              d-hh:mm:ss
#SBATCH --time=1-00:00:00

# Define the partition on which the job shall run. May be omitted.
# How much memory you need.
#SBATCH --partition=big  # Specify the desired partition, e.g. gpu, cpu or big (GPU is reserved for ML stuff)
## We want to run on htc-cmp[101-148], exlude all others
#SBATCH --exclude=htc-cmp[001-008,011-013,014-022,023,024-025,501-532]

# This is overwritten by the line after '>' in the executed line. CHANGE THE OUTPUT FILENAME THERE, NOT HERE!
#SBATCH --output=/home/htc/dkuzinow/SCRATCH/FrankWolfe_Bench/frank_wolfe_benchmark_%j.log

# Turn on mail notification. There are many possible self-explaining values:
# NONE, BEGIN, END, FAIL, ALL (including all aforementioned)
# For more values, check "man sbatch"
#SBATCH --mail-type=FAIL