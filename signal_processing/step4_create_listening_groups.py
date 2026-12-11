import json

import hydra
import pandas as pd
from omegaconf import DictConfig
from pathlib import Path
from clarity.utils.audiogram import Listener, Audiogram
import numpy as np
import random
from collections import defaultdict


def load_json(filepath: Path, sample_suffix: int | None = None):
    with open(filepath, "r") as file:
        data = json.load(file)

    n = sample_suffix or 1  # default = 1

    new_data = []
    for item in data:
        phrase_id = item["phrase_id"]

        for i in range(n):
            new_item = item.copy()  # fresh copy each time
            new_item["original_phrase_id"] = phrase_id
            new_item["phrase_id"] = f"{phrase_id}_Score{i + 1}"
            new_data.append(new_item)

    return new_data


def get_uniques_from_scenes(scenes, key):
    uniques = list()
    for scene in scenes:
        if key in scene:
            uniques.append(scene[key])
    return list(set(uniques))


def get_annotations_by_group(annotations, group_key):
    """
    Group annotations by a specific key.
    Args:
        annotations (list): List of annotations.
        group_key (str): Key to group annotations by.
    Returns:
        dict: Grouped annotations.
    """
    grouped_annotations = {}
    for annotation in annotations:
        key_value = annotation[group_key]
        if key_value not in grouped_annotations:
            grouped_annotations[key_value] = []
        grouped_annotations[key_value].append(annotation)
    return grouped_annotations


def spread_by_original(phrases_ids, scenes_by_phrase_id, min_gap=100):
    # Build a lookup: phrase_id -> original_phrase_id
    pid_to_original = {
        pid: scenes_by_phrase_id[pid][0]["original_phrase_id"]
        for pid in phrases_ids
    }

    placed = []
    remaining = list(phrases_ids)

    for _ in range(len(phrases_ids)):
        if not remaining:
            break
        # Find the first candidate that doesn't violate the min_gap constraint
        recent_originals = {
            pid_to_original[p]
            for p in placed[-min_gap:]
        }
        for i, candidate in enumerate(remaining):
            if pid_to_original[candidate] not in recent_originals:
                placed.append(remaining.pop(i))
                break
        else:
            # No valid candidate found — just place the least-bad one
            placed.append(remaining.pop(0))

    return placed



@hydra.main(
    version_base=None, config_name="create_prolific_groups", config_path="conf"
)
def main(cfg: DictConfig):

    random.seed(cfg.random_seed)
    output_dir = Path(cfg.path.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load and join scenes
    all_scenes = (
        load_json(output_dir / cfg.path.train_scenes_file)
        + load_json(output_dir / cfg.path.valid_scenes_file, 3)
        + load_json(output_dir / cfg.path.eval_scenes_file, 3)
    )

    # Step 1: Group scenes by phrase_id
    scenes_by_phrase_id = defaultdict(list)

    phrase_exclude = cfg.phrase_exclude
    phrase_include = cfg.phrase_include
    for scene in all_scenes:
        if phrase_exclude and scene["phrase_id"] in phrase_exclude:
            continue
        if phrase_include and scene["phrase_id"] not in phrase_include:
            continue
        scenes_by_phrase_id[scene["phrase_id"]].append(scene)

    # Step 2: Filter phrase_ids with at least 3 scenes
    phrases_ids = [pid for pid, scs in scenes_by_phrase_id.items() if len(scs) >= 1]

    # Step 3: Create 3 groups at a time by interpolating phrases
    random.shuffle(phrases_ids)
    phrases_ids = spread_by_original(phrases_ids, scenes_by_phrase_id, min_gap=cfg.tracks_per_group)

    all_groups = {}
    for idx in range(0, cfg.num_groups, 3):
        phrases_start = (idx // 3) * cfg.tracks_per_group
        phrases_end = phrases_start + cfg.tracks_per_group
        valid_phrase_ids = phrases_ids[phrases_start:phrases_end]

        if len(valid_phrase_ids) == 0:
            break

        groups = {
            f"groups_{idx + cfg.start_group_id + 0:03d}": [],
            f"groups_{idx + cfg.start_group_id + 1:03d}": [],
            f"groups_{idx + cfg.start_group_id + 2:03d}": [],
        }


        for valid_phrase in valid_phrase_ids:
            scenes = scenes_by_phrase_id[valid_phrase]
            random.shuffle(scenes)
            for scene_idx, scene in enumerate(scenes):
                track_data = {
                    "group_id": f"G{idx  + cfg.start_group_id + scene_idx:03d}",
                    "set": scene.get("set", ""),
                    "phrase_id": valid_phrase,
                    "original_phrase_id": scene["original_phrase_id"],
                    "scene_id": scene["scene_id"],
                    "artist": scene["artist"],
                    "track": scene["title"],
                    "filepath": scene["track_id"],
                    "start": scene["start"],
                    "end": scene["end"],
                    "transcription": scene["text"],
                    "severity": scene.get("severity", "No Impairment"),
                    "audiogram": scene.get("audiogram", {}),
                    "hoa": scene.get("hoa", {}),
                    "rir": scene.get("rir", {}),
                    "noise": scene.get("noise", {}),
                }
                groups[f"groups_{idx + cfg.start_group_id + scene_idx:03d}"].append(
                    track_data
                )

            # Save the full group
        all_groups.update(groups)
        for group_idx, group in groups.items():
            random.shuffle(group)
            group_file = output_dir / cfg.path.metadata_path / f"{group_idx}.json"
            group_file.parent.mkdir(parents=True, exist_ok=True)

            for i, s in enumerate(group):
                s["track_id"] = f"T{i + cfg.first_track :02d}"
            with open(group_file, "w") as f:
                json.dump(group, f, indent=4)
            print(f"Group {group_idx} saved with {len(group)} tracks.")

    phrases_dict = []
    for group_id, group_items in all_groups.items():
        for item in group_items:
            new_item = {
                'score': item['phrase_id'].split('_')[-1],  # Extract original phrase_id
                'original_phrase_id': item['original_phrase_id'],
                'group_id': int(item['group_id'][-3:]),
                'scene_id': item['scene_id'],
                "set": item["set"],
            }
            phrases_dict.append(new_item)

    df_all_groups = pd.DataFrame(phrases_dict)
    df_all_groups.to_csv(output_dir / cfg.path.metadata_path / "all_groups.csv", index=False)

if __name__ == "__main__":
    main()
