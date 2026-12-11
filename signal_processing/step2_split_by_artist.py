import json
import hydra
from omegaconf import DictConfig
from pathlib import Path
import random
import pandas as pd


def load_json_file(file_path: Path):
    """
    Load a JSON file and return its content.
    Args:
        file_path (Path): Path to the JSON file.
    Returns:
        dict: Content of the JSON file.
    """
    with open(file_path, "r") as f:
        return json.load(f)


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


def get_annotations(grouped_annotations, keys):
    """
    Get annotations for specific keys from grouped annotations.
    Args:
        grouped_annotations (dict): Grouped annotations.
        keys (list): List of keys to retrieve annotations for.
    Returns:
        list: Annotations corresponding to the specified keys.
    """
    selected_annotations = []
    for key in keys:
        selected_annotations.extend(grouped_annotations[key])
    return selected_annotations


def print_stat(train, valid, test):
    df_train = pd.DataFrame(train)
    df_valid = pd.DataFrame(valid)
    df_test = pd.DataFrame(test)

    # Count per genre
    count_train = df_train['genre'].value_counts()
    count_valid = df_valid['genre'].value_counts()
    count_test = df_test['genre'].value_counts()

    # Combine counts into a single table
    counts = pd.concat(
        [count_train, count_valid, count_test],
        axis=1,
        keys=["train", "valid", "eval"]
    ).fillna(0).astype(int)

    # Compute percentages
    percentages = counts.copy()
    for col in percentages.columns:
        percentages[col] = percentages[col] / percentages[col].sum() * 100


    # Rename percentage rows
    percentages.index = [f"{g} (%)" for g in percentages.index]
    counts.index = [f"{g} (count)" for g in counts.index]

    # Combine counts + percentages
    final_table = pd.concat([counts, percentages])

    # Sort rows (optional)
    final_table = final_table.sort_index()

    print(final_table)
    return final_table



def print_stat_by_track_majority(train, valid, test):
    def process(split):
        df = pd.DataFrame(split)

        # Get majority genre per track_id
        df_track = (
            df.groupby("track_id")["genre"]
            .agg(lambda x: x.value_counts().idxmax())
        )

        counts = df_track.value_counts()
        return counts

    count_train = process(train)
    count_valid = process(valid)
    count_test  = process(test)

    counts = pd.DataFrame({
        "train": count_train,
        "valid": count_valid,
        "eval": count_test
    }).fillna(0).astype(int)

    # Percentages
    percentages = counts.copy()
    for col in percentages.columns:
        percentages[col] = percentages[col] / percentages[col].sum() * 100

    # Formatting
    counts.index = [f"{g} (count)" for g in counts.index]
    percentages.index = [f"{g} (%)" for g in percentages.index]

    final_table = pd.concat([counts, percentages]).sort_index()

    print(final_table)
    return final_table


@hydra.main(
    version_base=None, config_name="split_train_valid_test", config_path="conf"
)
def main(cfg: DictConfig):
    output = Path(cfg.path.output_dir)
    annotations = load_json_file(output / cfg.path.annotation_file)

    random.seed(cfg.random_seed)
    unique_groups = get_annotations_by_group(annotations, cfg.split.group_key)

    keys_to_split = list(unique_groups.keys())
    random.shuffle(keys_to_split)

    num_train_samples = int(len(keys_to_split) * cfg.split.train_ratio)
    num_valid_samples = int(len(keys_to_split) * cfg.split.valid_ratio)
    num_test_samples = len(keys_to_split) - num_train_samples - num_valid_samples
    _train = keys_to_split[:num_train_samples]
    _valid = keys_to_split[num_train_samples : num_train_samples + num_valid_samples]
    _test = keys_to_split[-num_test_samples:]

    train_samples = get_annotations(unique_groups, _train)
    valid_samples = get_annotations(unique_groups, _valid)
    test_samples = get_annotations(unique_groups, _test)


    train_songs = list(set([x['track_id'] for x in train_samples]))
    valid_songs = list(set([x['track_id'] for x in valid_samples]))
    test_songs = list(set([x['track_id'] for x in test_samples]))

    print(f"Train -> Artists: {num_train_samples}, Tracks: {len(train_songs)}, Segments: {len(train_samples)}")
    print(f"Valid -> Artists: {num_valid_samples}, Tracks: {len(valid_songs)},Segments: {len(valid_samples)}")
    print(f"Eval  -> Artists: {num_test_samples}, Tracks: {len(test_songs)},Segments: {len(test_samples)}")

    final_table = print_stat(train_samples, valid_samples, test_samples)
    final_table.to_csv(output / "stat_per_segment.csv")
    print("")
    final_table = print_stat_by_track_majority(train_samples, valid_samples, test_samples)
    final_table.to_csv(output / "stat_per_track.csv")

    with open(output / cfg.path.train_file, "w") as f:
        json.dump(train_samples, f, indent=4)
    with open(output / cfg.path.valid_file, "w") as f:
        json.dump(valid_samples, f, indent=4)
    with open(output / cfg.path.test_file, "w") as f:
        json.dump(test_samples, f, indent=4)


if __name__ == "__main__":
    main()
