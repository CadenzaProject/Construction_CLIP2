#!/bin/bash
# Submit one SLURM training job per (backbone, layers, batch, lr) combination.
# Run from the baseline/ folder:  bash slurm/run.sh

# Layer specs use "enc[...]" for encoder layer indices (1-indexed).
# Multiple space-separated specs submit one job each.
declare -A BACKBONE_LAYERS
BACKBONE_LAYERS["whisper-base"]="enc[6]"
BACKBONE_LAYERS["whisper-medium"]="enc[24]"
BACKBONE_LAYERS["whisper-large-v3"]="enc[32]"

BACKBONES=("whisper-large-v3")
BATCHES=(32)
LRS=(1e-4)
DATASET=clip2

for backbone in "${BACKBONES[@]}"; do
    read -ra LAYERS <<< "${BACKBONE_LAYERS[$backbone]}"
    for layers in "${LAYERS[@]}"; do
        layers_str=$(echo "$layers" | tr -d '[],' | tr ' ' '-')
        for batch in "${BATCHES[@]}"; do
            for lr in "${LRS[@]}"; do

                output=outputs/${DATASET}/${backbone}-layers${layers_str}-epochs50-batch${batch}-lr${lr}-es10

                if [ -f "${output}/valid/results.json" ]; then
                    echo "Skipping (already done): $output"
                    continue
                fi

                sbatch --job-name="${backbone}" \
                    slurm/train_job.sh "$backbone" "$layers" "$batch" "$lr" "$layers_str" "$output" "$DATASET"
                echo "Submitted: $backbone  layers=$layers  batch=$batch  lr=$lr"
                echo "Exp: $output"
                echo

            done
        done
    done
done
