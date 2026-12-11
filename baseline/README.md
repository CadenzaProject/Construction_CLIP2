# CLIP2 baseline: Whisper-based lyric intelligibility predictor

This folder contains the baseline system described in the paper. It predicts the
lyric intelligibility score (listener correctness) of a music excerpt from its
audio, using a pre-trained Whisper encoder and a small regression head. The
model works on mono audio: stereo files are averaged to one channel.

## Files

| File | Purpose |
|---|---|
| `../../../Downloads/Construction_CLIP2/baseline/lyric_intelligibility_model.py` | Model: Whisper encoder, layer pooling and regression head |
| `../../../Downloads/Construction_CLIP2/baseline/clip_dataset.py` | Dataset and dataloaders for the CLIP / CLIP2 data |
| `../../../Downloads/Construction_CLIP2/baseline/train.py` | Training script |
| `../../../Downloads/Construction_CLIP2/baseline/test.py` | Evaluation and inference script |
| `../../../Downloads/Construction_CLIP2/baseline/conf/config.yaml` | Default configuration (Hydra) |
| `../../../Downloads/Construction_CLIP2/baseline/trivial_baselines.py` | Mean, random and severity-mean reference predictors |
| `../../../Downloads/Construction_CLIP2/baseline/slurm/run.sh`, `slurm/train_job.sh` | Scripts used to run the experiments on a SLURM cluster |

## Installation

From the repository root, install the baseline environment with
[uv](https://docs.astral.sh/uv/) (Python 3.11–3.13):

```bash
uv sync --group baseline
source .venv/bin/activate
cd baseline
```

`soundfile` needs the `libsndfile` system library.

## Data

Download the CLIP2 dataset from the Cadenza Challenge and arrange it as:

```
cadenza_data/clip2/
    metadata/
        train_metadata.json
        valid_metadata.json
    train/
        signals/<signal>.flac
        unprocessed/<signal>_unproc.flac
    valid/
        signals/<signal>.flac
        unprocessed/<signal>_unproc.flac
```

Each metadata record has the keys `signal`, `prompt`, `hearing_loss` and,
for labelled data, `correctness`.

## Training

```bash
python train.py \
    data.root_path=/path/to/cadenza_data/clip2 \
    model.backbone=whisper-large-v3 \
    "model.use_encoder_layers=[32]" \
    data.batch_size=32 train.lr=1e-4 train.finetune.lr=1e-7 \
    train.output_dir=outputs/clip2/whisper-large-v3-layers32
```

The training data is split 80/20 into train and dev sets, keeping all items
with the same lyric prompt on the same side (`data.strategy=by_prompt`).
Training runs for up to 50 epochs with early stopping on the dev loss. The
Whisper encoder is frozen for the first 4 epochs; from epoch 5 the selected
encoder layer and the two layers below it are fine-tuned with a lower learning
rate. The best checkpoint is saved as `best_model.pt` in the output folder.

## Evaluation

```bash
python test.py \
    test.checkpoint=outputs/clip2/whisper-large-v3-layers32/best_model.pt \
    test.output_dir=outputs/clip2/whisper-large-v3-layers32/valid \
    data.root_path=/path/to/cadenza_data/clip2 \
    test.split=valid \
    test.inference_only=false
```

This writes `results.json` (RMSE, MAE, Pearson and Spearman correlation,
overall and per hearing-loss severity), `predictions_complete.csv` and
diagnostic plots. With `test.inference_only=true` (the default) only
`predictions.csv` is written, which is what you need for data without labels.

## Running on a SLURM cluster

The experiments in the paper were run with:

```bash
cd baseline
bash slurm/run.sh
```

`../../../Downloads/Construction_CLIP2/baseline/slurm/train_job.sh` contains settings for the University of Sheffield HPC
(partitions, QoS, `module load`); change them for your cluster.

## Reference predictors

```bash
python trivial_baselines.py \
    --train /path/to/cadenza_data/clip2/metadata/train_metadata.json \
    --valid /path/to/cadenza_data/clip2/metadata/valid_metadata_evalai.json
```
