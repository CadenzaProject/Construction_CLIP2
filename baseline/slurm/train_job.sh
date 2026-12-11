#!/bin/bash
# SLURM job: train the mono baseline and evaluate it on the validation set.
# The #SBATCH options and the module line below are for the University of
# Sheffield HPC; adjust partition, QoS and modules for your cluster.
#SBATCH --export=PATH,LD_LIBRARY_PATH
#SBATCH --time=96:00:00
#SBATCH --job-name=B-Clip2
#SBATCH --mem=50GB
#SBATCH --mail-type=FAIL
#SBATCH --cpus-per-task=4
#SBATCH --partition=gpu,gpu-h100,gpu-h100-nvl
#SBATCH --qos=gpu
#SBATCH --gres=gpu:1

set -e   # abort on any error

module load libsndfile/1.2.2-GCCcore-12.3.0
source .venv/bin/activate

# ── Parameters from run.sh ────────────────────────────────────────────────────
# Positional args: backbone  layers  batch  lr  layers_str  output  dataset
backbone=${1:-whisper-large-v3}
layers=${2:-"enc[32]"}
batch=${3:-32}
lr=${4:-1e-4}
layers_str=${5:-$(echo "$layers" | tr -d '[],' | tr ' ' '-')}
output=${6:-experiment_temp}
dataset=${7:-clip2}

# Extract encoder layer list from "enc[X,Y,...]" format → "[X,Y,...]"
enc_layers=$(echo "$layers" | grep -oP '(?<=enc)\[[^\]]*\]')

# ── Fixed parameters ──────────────────────────────────────────────────────────
epochs=50
es_patience=10
lr_patience=5
finetune_epoch=5
finetune_layers=4
data_root=../cadenza_data/${dataset}
workers=${SLURM_CPUS_PER_TASK:-4}

lr_finetune=$(python3 -c "print(float('$lr') / 1000)")

echo "============================================================"
echo "  dataset         : $dataset"
echo "  backbone        : $backbone"
echo "  enc_layers      : $enc_layers"
echo "  batch           : $batch"
echo "  epochs          : $epochs"
echo "  lr head         : $lr"
echo "  lr finetune     : $lr_finetune"
echo "  finetune_epoch  : $finetune_epoch"
echo "  es_patience     : $es_patience"
echo "  lr_patience     : $lr_patience"
echo "  output          : $output"
echo "============================================================"

# ── Training ──────────────────────────────────────────────────────────────────
echo "Training (mono)..."
python train.py \
    model.backbone=$backbone \
    "model.use_encoder_layers=$enc_layers" \
    data.batch_size=$batch \
    train.epochs=$epochs \
    train.lr=$lr \
    train.finetune.epoch=$finetune_epoch \
    train.finetune.layers=$finetune_layers \
    train.finetune.lr=$lr_finetune \
    data.root_path=$data_root \
    train.output_dir=$output \
    data.num_workers=$workers \
    train.early_stopping.patience=$es_patience \
    train.lr_patience=$lr_patience \
    || { echo "Training failed."; exit 1; }

# ── Evaluation ────────────────────────────────────────────────────────────────
echo "Evaluating on the validation set..."
python test.py \
    test.checkpoint=$output/best_model.pt \
    test.output_dir=$output/valid \
    data.root_path=$data_root \
    test.split=valid \
    test.inference_only=false \
    data.num_workers=$workers \
    || { echo "Evaluation failed."; exit 1; }
