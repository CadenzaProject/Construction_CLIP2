from collections import Counter

import hydra
from omegaconf import DictConfig
from pathlib import Path
import logging
from utils.annotations import AnnotationWrapper, TrackAnnotation

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def process_song_annotations(
    track_annotation, cfg
) -> tuple[TrackAnnotation, int, int, int, int]:
    """
    Modifies `track_annotation.annotations`:
    1. Removes any annotation where any word appears more than N times in the text.
    2. Joins short segments with their consecutive neighbor if they meet the rules.
    3. Removes duplicate segments with the same text (keeps first).

    Args:
        track_annotation (TrackAnnotation): The track annotation to process.
        cfg (DictConfig): Configuration object containing parameters for processing.
    Returns:
        TrackAnnotation: A new TrackAnnotation object with processed annotations.
    """
    # Step 1: Remove annotations where any word appears more than N times
    discarded_not_joined = 0
    discarded_repeated_phrases = 0
    discarded_repeated_words = 0
    joined = 0

    # Step 2: Sort and join short segments
    anns = sorted(track_annotation.annotations, key=lambda x: x["ann_index"])

    new_annotations = []
    i = 0
    while i < len(anns):
        current = anns[i]
        # if current["track_id"] == "track_02b95d4f9cbbb0be5a02bf3e":
        #     print("here")

        # if current["reviews"] is False:
        #     discarded += 1
        #     i += 1
        #     continue

        if cfg.min_words_no_join <= current["word_count"] <= cfg.max_words:
            new_annotations.append(current)
            i += 1
            continue

        if i + 1 < len(anns):
            next_ann = anns[i + 1]

            if next_ann["ann_index"] == current["ann_index"] + 1:
                time_gap = next_ann["start"] - current["end"]
                total_wc = current["word_count"] + next_ann["word_count"]

                if (
                    time_gap <= cfg.max_separation
                    and cfg.min_words_no_join <= total_wc <= cfg.max_words
                ):
                    # Merge segments
                    merged = current.copy()
                    merged["start"] = current["start"]
                    merged["end"] = next_ann["end"]
                    merged["word_count"] = total_wc
                    merged["text"] = f"{current['text']} {next_ann['text']}"
                    merged["index"] = current["index"]
                    merged["phrase_id"] = f"{current['phrase_id']}"
                    if cfg.min_words_no_join <= merged["word_count"] <= cfg.max_words:
                        new_annotations.append(merged)
                        joined += 1
                        i += 2
                    else:
                        i += 1
                    continue

        # If not merged, keep original
        if cfg.min_words_no_join <= current["word_count"] <= cfg.max_words:
            new_annotations.append(current)
        else:
            discarded_not_joined += 1

        i += 1

    # Step 3: Remove duplicate texts (case-insensitive)
    seen_texts = set()
    deduped_annotations = []
    for ann in new_annotations:
        normalized_text = ann["text"].strip().lower()
        if normalized_text not in seen_texts:
            deduped_annotations.append(ann)
            seen_texts.add(normalized_text)
    discarded_repeated_phrases += len(new_annotations) - len(deduped_annotations)

    cleaned = []
    for ann in deduped_annotations:
        words = ann["text"].strip().lower().split()
        word_counts = Counter(words)
        if all(count <= cfg.max_word_repetition for count in word_counts.values()):
            cleaned.append(ann)
        else:
            discarded_repeated_words += 1

    return (
        TrackAnnotation(track_annotation.track_id, cleaned, cfg.labels_to_keep),
        discarded_not_joined,
        discarded_repeated_phrases,
        discarded_repeated_words,
        joined,
    )


def get_general_stats(input_file: Path, cfg: DictConfig):
    all_tracks_annotations = AnnotationWrapper(
        input_file, ["Corrected", "Discard", "New Transcription"]
    )

    total_number_tracks = len(all_tracks_annotations)
    total_number_annotations = len(
        [
            y
            for _, x in all_tracks_annotations.annotations.items()
            for y in x.annotations
        ]
    )

    rt_phrase = 0
    valid_phrase = 0
    rt_tracks_annotations = {
        track_id: track
        for track_id, track in all_tracks_annotations.annotations.items()
        if any(ann["labels"] == "New Transcription" for ann in track.annotations)
    }
    for track, track_annotations in rt_tracks_annotations.items():
        for ann in track_annotations.annotations:
            if ann["labels"] == "New Transcription":
                rt_phrase += 1
            elif ann["labels"] == "Corrected":
                valid_phrase += 1

    total_rt_tracks = len(rt_tracks_annotations)
    total_number_annotations_rt = len(
        [
            y
            for _, x in all_tracks_annotations.annotations.items()
            for y in x.annotations
            if y["labels"] == "New Transcription"
        ]
    )

    rv_tracks_annotations = {
        track_id: track
        for track_id, track in all_tracks_annotations.annotations.items()
        if all(ann["labels"] == "Review Vocabulary" for ann in track.annotations)
    }
    total_rv_tracks = len(rv_tracks_annotations)
    total_number_annotations_rv = len(
        [
            y
            for _, x in all_tracks_annotations.annotations.items()
            for y in x.annotations
            if y["labels"] == "Review Vocabulary"
        ]
    )

    discard_tracks_annotations = {
        track_id: track
        for track_id, track in all_tracks_annotations.annotations.items()
        if all(ann["labels"] == "Discard" for ann in track.annotations)
    }
    total_discard_tracks = len(discard_tracks_annotations)
    total_discard_annotations = len(
        [
            y
            for _, x in all_tracks_annotations.annotations.items()
            for y in x.annotations
            if y["labels"] == "Discard"
        ]
    )

    total_valid_annotations = len(
        [
            y
            for _, x in all_tracks_annotations.annotations.items()
            for y in x.annotations
            if y["labels"] == "Corrected"
        ]
    )

    stats = {
        "total_tracks": total_number_tracks,
        "rt_tracks": total_rt_tracks,
        "rv_tracks": total_rv_tracks,
        "discard_tracks": total_discard_tracks,
        "total_annotations": total_number_annotations,
        "rt_annotations": total_number_annotations_rt,
        "rv_annotations": total_number_annotations_rv,
        "discard_annotations": total_discard_annotations,
        "valid_annotations": total_valid_annotations,
        "rt_phrase": rt_phrase,
        "valid_phrase": valid_phrase,
    }
    return stats


@hydra.main(version_base=None, config_name="clean_annotations", config_path="conf")
def main(cfg: DictConfig):
    input_file = Path(cfg.path.annotations_input) / cfg.path.annotation_file
    output_file = (
        Path(cfg.path.annotations_output) / cfg.path.annotation_file
    ).with_suffix(".clean.json")
    output_file.parent.mkdir(parents=True, exist_ok=True)

    initial_stats = get_general_stats(input_file, cfg)

    # Load annotations from the input file and process them
    tracks_annotations = AnnotationWrapper(
        input_file,
        cfg.labels_to_keep,
        cfg.labels_to_exclude,
        beep_dict_path=cfg.path.beep_path,
    )

    # Create an output annotation wrapper for valid annotations
    out_valid_annotations = AnnotationWrapper()

    out_long_annotations = AnnotationWrapper()
    long_tracks = 0
    long_annotations_count = 0

    initial_tracks = len(tracks_annotations)
    initial_annotations = len(
        [y for _, x in tracks_annotations.annotations.items() for y in x.annotations]
    )

    valid_tracks = 0
    discarded_tracks = 0

    joined_segments = 0
    valid_annotations = 0
    total_discarded_not_joined = 0
    total_discarded_repeated_phrases = 0
    total_discarded_repeated_words = 0

    for idx, track_annotation in enumerate(tracks_annotations, 1):
        # Fileter between min and max words - 1-10 by default
        valid_ann, long_annotations = track_annotation.filter_segments_by_word_range(
            cfg.min_words, cfg.max_words
        )

        if len(long_annotations) > 0:
            out_long_annotations.add_annotation(
                long_annotations.track_id,
                long_annotations.annotations,
                cfg.labels_to_keep,
            )
            long_tracks += 1
            long_annotations_count += len(long_annotations)

        if len(valid_ann) == 0:
            logger.info(
                f"[{idx:04d}|{len(tracks_annotations)}]...Track "
                f"{track_annotation.track_id} has no valid annotations."
                f"Annotations: {len(track_annotation.annotations)}"
            )
            logger.info(track_annotation.annotations)
            discarded_tracks += 1
        else:
            before_join_count = len(valid_ann.annotations)

            (
                valid_ann_joined,
                discarded_not_joined,
                discarded_repeated_phrases,
                discarded_repeated_words,
                joined,
            ) = process_song_annotations(valid_ann, cfg)
            after_join_count = len(valid_ann_joined.annotations)

            discarded_tracks += 1 if after_join_count == 0 else 0
            total_discarded_repeated_words += discarded_repeated_words
            total_discarded_repeated_phrases += discarded_repeated_phrases
            total_discarded_not_joined += discarded_not_joined

            if after_join_count < before_join_count:
                pass
                # logger.info(
                #     f"[{idx:04d}|{len(tracks_annotations)}]Track {track_annotation.track_id} "
                #     f"change from {before_join_count} valid annotations, "
                #     f"to {after_join_count} annotations."
                # )
            if after_join_count > 0:
                valid_tracks += 1
                valid_annotations += len(valid_ann_joined.annotations)
                joined_segments += joined

                out_valid_annotations.add_annotation(
                    valid_ann_joined.track_id,
                    valid_ann_joined.annotations,
                    cfg.labels_to_keep,
                )

    # Save the cleaned annotations to the output file
    out_valid_annotations.save(output_file)
    out_long_annotations.save(output_file.with_suffix(".long_annotation.json"))

    logger.info("#" * 30)
    logger.info(f"Total number of tracks: {initial_stats['total_tracks']}")
    logger.info(f"Tracks with Review Transcription: {initial_stats['rt_tracks']}")
    logger.info(f"Tracks with Review Vocabulary: {initial_stats['rv_tracks']}")
    logger.info(f"Tracks only Discard: {initial_stats['discard_tracks']}")
    logger.info(f"Tracks with Valid annotations to process: {initial_tracks}")

    logger.info(f"Valid tracks after cleaning: {valid_tracks}")
    logger.info(f"Discarded tracks during cleaning: {discarded_tracks}")
    logger.info("-" * 30)

    logger.info(f"Initial number of annotations: {initial_annotations}")
    logger.info(f"Joined segments: {joined_segments}")
    logger.info(f"Discarded annotations not joined: {total_discarded_not_joined}")
    logger.info(f"Discarded repeated phrases: {total_discarded_repeated_phrases}")
    logger.info(
        f"Discarded phrases with repeated words: {total_discarded_repeated_words}"
    )
    logger.info(f"Valid annotations after cleaning: {valid_annotations}")

    logger.info("=" * 30)

    logger.info(f"Tracks with long segments at this stage: {long_tracks}")
    logger.info(f"Long annotations: {long_annotations_count}")

    logger.info("=" * 30)

    logger.info(f"Review Transcription phrases: {initial_stats['rt_phrase']}")
    logger.info(
        f"Valid phrases from Review transcription songs: {initial_stats['valid_phrase']}"
    )


if __name__ == "__main__":
    main()
