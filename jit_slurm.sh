#!/bin/bash
#SBATCH --nodelist=chacha
#SBATCH --job-name=jit
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=44
#SBATCH --mem-per-cpu=4G
#SBATCH --time=48:00:00
#SBATCH --gres=gpu:1
#SBATCH --mail-type=begin
#SBATCH --mail-type=end 

# GPU(s) given to this job and what is already running on them (diagnoses out-of-memory errors)
echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv
nvidia-smi --query-compute-apps=pid,used_memory --format=csv

apptainer exec --nv \
    --bind $PHOTOCAST_DATA_DIR/images:$PWD/data/images:ro \
    --bind $PHOTOCAST_DATA_DIR/weather:$PWD/data/weather:ro \
    --bind $PHOTOCAST_OUTDIR/runs:$PWD/results \
    $HOME/.apptainer/jit.sif \
    $1