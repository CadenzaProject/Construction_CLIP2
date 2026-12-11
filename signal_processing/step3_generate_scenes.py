import json

import hydra
from omegaconf import DictConfig
from pathlib import Path
from clarity.utils.audiogram import Listener, Audiogram
import numpy as np
import random
import soundfile as sf


def compute_severity(audiogram: Audiogram) -> str:
    """
    Compute the severity of hearing loss based on the audiogram.
    Args:
        audiogram (dict): Audiogram data.
    Returns:
        str: Severity of hearing loss.
    """
    freqs = [500, 1000, 2000, 4000]
    critical_freqs = np.isin(audiogram.frequencies, freqs)

    critical_levels = audiogram.levels[critical_freqs]
    impairment_degree = np.mean(critical_levels) if len(critical_levels) > 0 else 0

    if impairment_degree < 20:
        return "Nothing"
    elif impairment_degree < 35:
        return "Mild"
    elif impairment_degree < 50:
        return "Moderate"
    elif impairment_degree < 65:
        return "Moderately Severe"
    elif impairment_degree < 80:
        return "Severe"
    elif impairment_degree >= 80:
        return "Profound"
    return "Unknown"


def get_audiograms_list(listeners, severity):
    audiograms_to_use = []
    for listener_id, listener_data in listeners.items():
        if compute_severity(listener_data.audiogram_left) == severity:
            audiograms_to_use.append(
                {
                    "listener_id": listener_id,
                    "levels": listener_data.audiogram_left.levels,
                    "frequencies": listener_data.audiogram_left.frequencies,
                    "ear": "left",
                    "severity": severity,
                }
            )
        if compute_severity(listener_data.audiogram_right) == severity:
            audiograms_to_use.append(
                {
                    "listener_id": listener_id,
                    "levels": listener_data.audiogram_right.levels,
                    "frequencies": listener_data.audiogram_right.frequencies,
                    "ear": "right",
                    "severity": severity,
                }
            )

    return audiograms_to_use


def choice_noise(noises_info: dict, min_duration: float, audio_path: Path)-> tuple[str, float]:
    # Filter to only candidates that are long enough
    valid_noises = {
        nid: info for nid, info in noises_info.items()
        if info['frames'] > min_duration * info['samplerate']
    }

    if not valid_noises:
        raise ValueError(f"No noise files longer than {min_duration}s found.")

    noise_id = random.choice(list(valid_noises.keys()))
    info = valid_noises[noise_id]
    max_start = info['frames'] - int(min_duration * info['samplerate'])
    start = random.randint(0, max_start) / info['samplerate']  # in seconds

    return noise_id, info['path'], round(start, 2)


@hydra.main(
    version_base=None, config_name="generate_samples_meta", config_path="conf"
)
def main(cfg: DictConfig):
    # Set random seed
    random.seed(cfg.random_seed)

    # set out path
    out_path = Path(cfg.path.output_dir)
    metadata_path = Path(cfg.path.metadata_path)


    for dataset in cfg.set:

        audio_path = Path(cfg.path.audio_path) / dataset

        # Load audiograms
        audiograms_path = Path(cfg.path.audiograms) / f"listeners.{dataset}.json"
        listeners = Listener.load_listener_dict(audiograms_path)

        with open(out_path / cfg.path.annotation_file / f"annotations.{dataset}.json", "r") as f:
            annotations = json.load(f)
        audiograms_to_use = {x: get_audiograms_list(listeners, x) for x in cfg.loss_target}

        # Load HOAs
        with open(metadata_path / f"hoa.{dataset}.json", "r") as f:
            hoas_dict = json.load(f)
        hoas = list(hoas_dict.keys())

        # load hrirs
        with open(metadata_path / f"rir.{dataset}.json", "r") as f:
            rirs = json.load(f)
        rirs = list(rirs.keys())

        # load noises
        with open(metadata_path / f"wham.{dataset}.json", "r") as f:
            noises = json.load(f)
        noises = list(noises.keys())

        noises_info = {
            nid: {'frames': sf.info(audio_path / 'Noise' / f"{nid}.wav").frames,
                  'samplerate':sf.info(audio_path / 'Noise' / f"{nid}.wav").samplerate,
                  'path': f'{dataset}/Noise/{nid}.wav'
                  }   for nid in noises
        }
        noise_range = list(cfg.noise_range)

        scenes = []
        if dataset == "train":
            idx = 10001
        elif dataset == "valid":
            idx = 50001
        elif dataset == "eval":
            idx = 60001
        else:
            raise ValueError(f"Unknown set: {dataset}")

        for annotation in annotations:
            hoa = random.choice(hoas)

            rir = random.choice(rirs)
            head_direction = int(np.random.choice(np.arange(0, 360, 5), 1)[0])
            loudspeakers = np.random.choice([1, 2, 3], replace=False, size=2).astype(int).tolist()

            curr_annotation = annotation.copy()
            curr_annotation_duration = float(curr_annotation["end"]) - float(curr_annotation['start'])

            noise, noise_path, start = choice_noise(noises_info, curr_annotation_duration, audio_path)

            curr_annotation["set"] = dataset
            curr_annotation["scene_id"] = f"S{idx:05d}"
            curr_annotation["hoa"] = {
                'hoa': hoa, 'rt60': hoas_dict[hoa]['rt60_mid_src1']}
            curr_annotation["rir"] = {'rir_file': rir, 'head_direction': head_direction, 'loudspeakers': loudspeakers}
            curr_annotation['noise'] = {
                'noise_file': noise_path, 'start': start, 'end': round(start + curr_annotation_duration, 2),
                'snr': round(random.uniform(noise_range[0], noise_range[1]), 2)
            }
            curr_annotation["severity"] = "No Impairment"

            scenes.append(curr_annotation)
            idx += 1

            for severity in cfg.loss_target:
                for _ in range(cfg.samples_per_severity):
                    curr_annotation = annotation.copy()
                    curr_annotation["set"] = dataset
                    curr_annotation["scene_id"] = f"S{idx:05d}"
                    curr_annotation["hoa"] = {
                        'hoa': hoa, 'rt60': hoas_dict[hoa]['rt60_mid_src1']}
                    curr_annotation["rir"] = {'rir_file': rir, 'head_direction': head_direction, 'loudspeakers': loudspeakers}
                    curr_annotation['noise'] = {
                        'noise_file': noise_path, 'start': start, 'end': round(start + curr_annotation_duration, 2),
                        'snr': round(random.uniform(noise_range[0], noise_range[1]), 2)
                    }
                    curr_annotation["severity"] = severity

                    audiogram = random.choice(audiograms_to_use[severity])
                    curr_annotation["audiogram"] = {
                        "frequencies": audiogram["frequencies"].tolist(),
                        "levels": audiogram["levels"].tolist(),
                        "ear": audiogram["ear"],
                        "listener_id": audiogram["listener_id"],
                        "severity": audiogram["severity"],
                    }
                    idx += 1

                    scenes.append(curr_annotation)

        out_file = out_path / cfg.path.scenes_file / f"scenes_to_prolific.{dataset}.json"
        out_file.parent.mkdir(parents=True, exist_ok=True)
        with open(out_file, "w") as f:
            json.dump(scenes, f, indent=4)


if __name__ == "__main__":
    main()
