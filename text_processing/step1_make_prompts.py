import json
import hydra

import pandas as pd

from omegaconf import DictConfig
from pathlib import Path
from tools.text_cleaner import TextCleaner


COLUMNS: list[str] = [
    "phrase_id",
    "ls_task_id",
    "artist",
    "genre",
    "title",
    "track_id",
    "start",
    "end",
    "text",
    "prompt",
]


@hydra.main(
    version_base=None, config_name="check_gt_transcriptions", config_path="conf"
)
def main(cfg: DictConfig):

    output_dir = Path(cfg.path.output_dir)
    ground_truth_path = Path(cfg.path.ground_truth)

    with open(ground_truth_path, "r") as f:
        ground_truth = json.load(f)

    cleaner = TextCleaner(cfg.path.contractions_file, cfg.path.spellings_file)

    number_fix = 0
    for item in ground_truth:
        # Clean the transcription and set the larger alternative as the prompt
        transcription = item["text"]

        if len(cleaner(transcription, descending=True)) > 1:
            print(cleaner(transcription, descending=True))

        prompt = cleaner(transcription, descending=True)[0]
        item["prompt"] = prompt
        if transcription.lower() != prompt.lower():
            print(
                f"Fixed phrase_id {item['phrase_id']}: "
                f"{transcription} -> {prompt}"
            )
            number_fix += 1

    df_ground_truth = pd.DataFrame(ground_truth)
    df_ground_truth.sort_values(by=["phrase_id"], inplace=True)

    out_file = output_dir / cfg.path.ground_truth_check_dir / ground_truth_path.name
    out_file.parent.mkdir(parents=True, exist_ok=True)

    df_ground_truth = df_ground_truth[COLUMNS]

    df_ground_truth.to_json(
        out_file,
        orient="records",
        indent=4,
    )

    # df_ground_truth.to_csv(
    #     out_file.with_suffix(".csv"),
    #     index=False,
    # )

    print(f"Number of fixed transcriptions: {number_fix} / {len(ground_truth)}")


if __name__ == "__main__":
    main()
