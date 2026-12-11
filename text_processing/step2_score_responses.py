"""
Module to join tasks from Prolific with the Ground Truth Samples
"""

from omegaconf import DictConfig
from pathlib import Path
from tools.pron_dictionary import PronDictionary
from tools.scorer import SentenceScorer
from tools.text_cleaner import TextCleaner

import json
import hydra
import inflect
import re

import pandas as pd

p = inflect.engine()

def process_sample_phoneme(
        sample,
        scorer
):
    ref = sample['prompt_pronunciation'].replace('-', ' ')
    hyp = sample['response_pronunciation'].replace('-', ' ')
    response = scorer.score(ref, hyp)

    return {
        'phoneme_hits': response['hits'],
        'phoneme_total': response['total_words'],
        'phoneme_correctness': response['hits'] / response['total_words'],
    }

def process_sample(
    sample_response,
    sample_prompt,
    cleaner: TextCleaner,
    scorer: SentenceScorer,
    cfg: DictConfig,
):
    """
    Process a single sample response and prompt to generate alternative pronunciations.
    """
    prompt = str(sample_prompt.get("prompt", ""))
    response = str(sample_response.get(cfg.response_column, ""))

    response = cleaner(response)
    return scorer.score(
        prompt,
        response,
    )


def load_prompts(groups_paths, corrected_prompts, clean_groups):
    """
    Load prompts from the specified paths.
    """

    # Groups that were re-run: responses for the old group ID are matched to
    # the scenes of its replacement group (see group_remap in the config).
    clean_groups = dict(clean_groups)
    corrected_prompts = {x["phrase_id"]: x for x in corrected_prompts}
    prolific_groups_ = []
    for path in groups_paths:
        with open(path, "r") as f:
            prolific_groups_.extend(json.load(f))

    prolific_groups = {f"{clean_groups[x['group_id']] if x['group_id'] in clean_groups else x['group_id']}-{x['track_id']}": x for x in prolific_groups_}

    out_prompt = {}
    for idx, prt in prolific_groups.items():
        phrase_id = prt.get("phrase_id", "")
        phrase_id_prompt = phrase_id[:-7]

        out_prompt[idx] = {}
        out_prompt[idx]["phrase_id_prompt"] = phrase_id_prompt
        out_prompt[idx]["genre"] = corrected_prompts[phrase_id_prompt].get("genre", "")
        out_prompt[idx]["artist"] = corrected_prompts[phrase_id_prompt].get("artist", "")
        out_prompt[idx]["title"] = corrected_prompts[phrase_id_prompt].get("title", "")
        out_prompt[idx]["start"] = corrected_prompts[phrase_id_prompt].get("start", "")
        out_prompt[idx]["end"] = corrected_prompts[phrase_id_prompt].get("end", "")

        out_prompt[idx]["phrase_id"] = phrase_id
        out_prompt[idx]["set"] = prt.get("set", "")
        out_prompt[idx]["group_id"] = prt.get("group_id", "")
        out_prompt[idx]["track_id"] = prt.get("track_id", "")
        out_prompt[idx]["scene_id"] = prt.get("scene_id", "")
        out_prompt[idx]["ear"] = prt.get("ear", "")
        out_prompt[idx]["start"] = prt.get("start", "")
        out_prompt[idx]["end"] = prt.get("end", "")
        out_prompt[idx]["filepath"] = prt.get("filepath", "")
        out_prompt[idx]["frequencies"] = prt.get("frequencies", "")
        out_prompt[idx]["levels"] = prt.get("levels", "")
        out_prompt[idx]["listener_id"] = prt.get("listener_id", "")
        out_prompt[idx]["severity"] = prt.get("severity", "No Loss")
        out_prompt[idx]["snr"] = prt.get("snr", "")
        out_prompt[idx]['noise_file'] = prt.get("noise_file", "")
        out_prompt[idx]['hrir'] = prt.get("hrir", "")
        out_prompt[idx]['loudspeaker_positions'] = prt.get("loudspeaker_positions", "")
        out_prompt[idx]['head_direction'] = prt.get("head_direction", "")
        out_prompt[idx]['hoa'] = prt.get("hoa", "")


        out_prompt[idx]["transcription"] = corrected_prompts[phrase_id_prompt]["text"]
        out_prompt[idx]["prompt"] = corrected_prompts[phrase_id_prompt]["prompt"]

    # dataset for each Phrase-id
    phrase_set = {}
    for idx, prt in out_prompt.items():
        phrase_id = prt.get("phrase_id", "")
        # listener = prt.get("listener_id", None)
        # if listener:
        #     if listener[1] == "6":
        #         dataset = "eval"
        #     elif listener[1] == "5":
        #         dataset = "valid"
        #     else:
        #         dataset = "train"
        # else:
        #     continue

        if phrase_id not in phrase_set:
            phrase_set[phrase_id] = prt.get("set", "")  # #dataset
    return out_prompt, phrase_set


@hydra.main(version_base=None, config_name="score_responses", config_path="conf")
def main(cfg: DictConfig):
    output_dir = Path(cfg.path.output_dir)

    # Load prolific responses
    responses = []
    for prolific_file in cfg.path.prolific:
        responses.append(pd.read_csv(prolific_file))
    df_responses = pd.concat(responses)
    df_discard_prolific = pd.read_csv(cfg.path.prolific_exclude)

    df_responses = df_responses[~df_responses["participant_id"].isin(df_discard_prolific["prolific_id"])]
    df_responses = df_responses.groupby(cfg.group_column).filter(lambda x: len(x) >= cfg.min_responses_per_group)

    responses = {}
    for _, row in df_responses.iterrows():

        idx = f"{row[cfg.group_column]}-{row[cfg.filename_column][:-5]}-{row['participant_id']}"
        # if idx in responses:
        #     print(f"Skipping sample {idx} due to duplicate.")
        #     print(responses[idx])
        #     print(row.to_dict())
        #     continue

        row[cfg.response_column] = str(row[cfg.response_column]).replace("¢", " ").strip()
        responses[idx] = row.to_dict()

    # Load prompts
    groups_paths = [x for x in Path(cfg.path.groups_dir).glob("group*.json")]
    # groups_paths += [x for x in Path(cfg.path.groups_dir2).glob("group*.json")]

    with open(cfg.path.prompts, "r") as f:
        corrected_prompts = json.load(f)

    prompts, phrase_set = load_prompts(groups_paths, corrected_prompts, cfg.group_remap)

    # Pronunciation, contractions, and spellings
    pron_dict = PronDictionary(cfg.path.beep)
    pron_dict.add_dict(cfg.path.beep_extension)

    scorer = SentenceScorer(
        pron_dict=pron_dict,
    )
    cleaner = TextCleaner(
        contractions_file=cfg.path.contractions,
        spellings_file=cfg.path.spellings_corrections,
        alternative_words_file=cfg.path.alternative_words,
    )

    # Discarded Segments
    discarded_segments = pd.read_csv(
        Path(cfg.path.discarded_segments),
    )["phrase_id"].tolist()

    # Process samples and generate metadata
    samples_metadata = []
    discarded = 0
    for idx, sample_response in responses.items():
        prompt_idx = idx[:8]
        sample_prompt = prompts.get(prompt_idx, {})
        # if (
        #     f"{sample_response[cfg.group_column]}-{sample_response[cfg.filename_column][:-5]}"
        #     in discarded_segments
        # ):
        if sample_prompt == {}:
            print(f"Skipping sample {idx} due to missing prompt.")
            continue

        disc = 0
        if sample_prompt['phrase_id_prompt'] in discarded_segments:
            print(f"Discarding sample {idx} - {sample_prompt['phrase_id_prompt']} due to discarded segments.")
            discarded += 1
            disc = 1

        # if f"{sample_prompt['group_id']}-{sample_prompt['track_id']}" == "G010-T04":
        #     print(sample_prompt)

        # Word-level score
        sample = process_sample(
            sample_response, sample_prompt, cleaner=cleaner, scorer=scorer, cfg=cfg
        )

        # Phoneme-level score
        sample.update(
            process_sample_phoneme(sample, scorer)
        )

        try:
            phrase_set[sample_prompt["phrase_id"]]
        except KeyError:
            print(f"Phrase ID {sample_prompt['phrase_id']} not found in phrase_set.")


        # Add extra metadata
        sample.update(
            {
                'original_transcription': sample_prompt.get("transcription", ""),
                'original_response': sample_response.get(cfg.response_column, ""),
                "set": phrase_set[sample_prompt["phrase_id"]],
                "response_id": idx,
                "response_prompt": prompt_idx,
                "participant_id": sample_response.get(cfg.participant_column, ""),
                "phrase_id": sample_prompt.get("phrase_id", ""),
                "phrase_id_prompt": sample_prompt.get("phrase_id_prompt", ""),
                "start": sample_prompt.get("start", ""),
                "end": sample_prompt.get("end", ""),
                "scene_id": sample_prompt.get("scene_id", ""),
                "HL_severity": sample_prompt.get("severity", ""),
                "listener": sample_prompt.get("listener_id", ""),
                "frequencies": sample_prompt.get("frequencies", ""),
                "levels": sample_prompt.get("levels", ""),
                "snr": sample_prompt.get("snr", ""),
                "noise_file": sample_prompt.get("noise_file", ""),
                "hrir": sample_prompt.get("hrir", ""),
                "loudspeaker_positions": sample_prompt.get("loudspeaker_positions", ""),
                "head_direction": sample_prompt.get("head_direction", ""),
                "hoa": sample_prompt.get("hoa", ""),
                "timestamp": sample_response.get(cfg.timestamp_column, ""),
                "discarded": disc,
            }
        )
        samples_metadata.append(sample)


    df_samples = pd.DataFrame(samples_metadata)
    df_samples.sort_values(by=["response_id"], inplace=True)

    df_samples = df_samples[
        [
            "response_prompt",
            "scene_id",
            "set",
            "response_id",
            "phrase_id_prompt",
            "phrase_id",
            "participant_id",
            "start",
            "end",
            "HL_severity",
            "snr",
            "prompt",
            "original_transcription",
            "response",
            "original_response",
            "prompt_pronunciation",
            "response_pronunciation",
            "hits",
            "substitutions",
            "deletions",
            "insertions",
            "total_words",
            "wer",
            "correctness",
            "phoneme_hits",
            "phoneme_total",
            "phoneme_correctness",
            "timestamp",
            "discarded"
        ]
    ]

    out_file = output_dir / cfg.path.metadata
    out_file.parent.mkdir(parents=True, exist_ok=True)

    df_samples.to_json(out_file, orient="records", indent=4)

    df_samples.to_csv(out_file.with_suffix(".csv"), index=False)

    print(f"Discarded {discarded} samples due to discarded segments.")
if __name__ == "__main__":
    main()
