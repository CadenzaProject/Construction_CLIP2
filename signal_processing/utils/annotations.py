from __future__ import annotations

import json
from pathlib import Path
from collections import OrderedDict
from omegaconf import ListConfig
import pandas as pd
import re
import string


def load_beep_dict(file_path):
    known_words = set()
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip() and not line.startswith("#"):  # Skip comments
                word = line.split()[0].lower()
                known_words.add(word)
    return known_words


class AnnotationWrapper:
    def __init__(
        self,
        annotation_path: str | Path | None = None,
        labels: list[str] | None = None,
        labels_exclude: list[str] | None = None,
        beep_dict_path: str | Path | None = None,
    ):
        """
        Initialize the AnnotationWrapper with a path to a JSON file containing annotations.
        If no ```annotation path``` is provided, it initializes with an empty annotation list.

        Args:

        annotation_path: Path to the JSON file containing annotations.
            If None, initializes with an empty list.
        output_path: Path where processed annotations will be saved.
            If None, defaults to an annotation file with a default name.
        labels: Optional list of labels to filter annotations. Default to 'Valid'
        labels_exclude: Optional list of tracks with any segment labelled as this.
        beep_dict_path: Optional path to a file containing known words for filtering.
        """

        self.known_words = load_beep_dict(beep_dict_path) if beep_dict_path else None

        if labels is None:
            labels = ["Valid"]
        if not isinstance(labels, list) and not isinstance(labels, ListConfig):
            labels = [labels]
        self.labels = [lb.lower() for lb in labels]

        self.labels_exclude = (
            [lb.lower() for lb in labels_exclude] if labels_exclude else None
        )

        # If no annotation path is provided, initialize with empty annotations
        if annotation_path is None:
            self.annotation_path = None
            self.annotations = OrderedDict({})
            self.track_ids = []
            return

        # Ensure annotation_path is a Path object
        if isinstance(annotation_path, str):
            annotation_path = Path(annotation_path)
        self.annotation_path = annotation_path
        self.annotations = OrderedDict(sorted(self.load_annotations().items()))

        if self.labels_exclude:
            self.exclude_song_by_labels()

        self.track_ids = list(self.annotations.keys())

    def exclude_song_by_labels(self):
        track_id_exclude = set()
        for track_id, annotation in self.annotations.items():
            for ann in annotation.annotations:
                if ann["labels"].lower() in self.labels_exclude:
                    track_id_exclude.add(track_id)
        self.annotations = {
            k: item for k, item in self.annotations.items() if k not in track_id_exclude
        }

    def load_annotations(self):
        """Load annotations from a JSON file."""
        with open(self.annotation_path, "r") as file:
            ann_json = json.load(file)
        all_annotations = self.group_by_track_id(ann_json)
        return {key: value for key, value in all_annotations.items() if len(value) > 0}

    def group_by_track_id(self, annotation_list: list):
        """Group annotations by track ID."""
        grouped_annotations = {}
        for annotation in annotation_list:
            track_id = annotation["track_id"]

            if self.known_words:
                words = re.findall(r"\b\w+(?:'\w+)?\b", annotation["text"].lower())
                annotation["unknown_words"] = [
                    word for word in words if word not in self.known_words
                ]

            if track_id not in grouped_annotations:
                grouped_annotations[track_id] = []
            grouped_annotations[track_id].append(annotation)

        return {
            track_id: TrackAnnotation(track_id, annotation, self.labels)
            for track_id, annotation in grouped_annotations.items()
            if len(annotation) > 0
        }

    def save(self, output_path):
        """Save the annotations to the output path."""
        out_annotations = []
        for _, annotation in self.annotations.items():
            out_annotations.extend(annotation.annotations)

        with open(output_path, "w") as file:
            json.dump(
                out_annotations,
                file,
                indent=4,
            )

        # df = pd.DataFrame(out_annotations)[
        #     [
        #         "phrase_id",
        #         "artist",
        #         "album",
        #         "title",
        #         "word_count",
        #         "start",
        #         "end",
        #         "unknown_words",
        #         "text",
        #     ]
        # ]
        # df.to_csv(output_path.with_suffix(".csv"), index=False)

    def __len__(self):
        """Return the number of unique track IDs."""
        return len(self.track_ids)

    def __getitem__(self, index: str | int) -> TrackAnnotation:
        """Get the annotations for a specific track ID."""
        if isinstance(index, int):
            track_id = self.track_ids[index]
        elif isinstance(index, str):
            track_id = index
        else:
            raise TypeError("Index out of range or invalid type.")

        return self.annotations[track_id]

    def __call__(self, index: str | int) -> TrackAnnotation:
        """Allow the object to be called like a function to get annotations."""
        return self.__getitem__(index)

    def add_annotation(self, new_id: str, new_ann: list, labels_to_keep: list = None):
        """Add a new annotation to the wrapper."""
        if new_id not in self.track_ids:
            new_annotation = TrackAnnotation(new_id, new_ann, labels_to_keep)
            self.annotations[new_id] = new_annotation
            self.track_ids.append(new_id)
        else:
            for annotation in self.annotations:
                if annotation.track_id == new_id:
                    annotation.annotations.extend(new_ann)
                    break

        self.annotations = OrderedDict(sorted(self.annotations.items()))
        self.track_ids = list(self.annotations.__dict__.keys())


class TrackAnnotation:
    def __init__(
        self,
        track_id: str,
        annotation_list: list = None,
        labels_to_keep: list = None,
    ):
        """
        Initialize a TrackAnnotation object with a track ID and an optional list of annotations.

        Args:
        track_id: The unique identifier for the track.
        annotation_list: A list of annotations for the track. If None, initializes with an empty list.
        labels_to_keep: Optional list of labels to filter annotations. If None, all annotations are kept.
        """

        if labels_to_keep is None:
            labels_to_keep = ["valid"]
        else:
            labels_to_keep = [lb.lower() for lb in labels_to_keep]

        self.track_id = track_id
        self.annotations = (
            []
            if annotation_list is None
            else [
                x for x in annotation_list if x.get("labels").lower() in labels_to_keep
            ]
        )

    def __len__(self):
        """Return the number of annotations for this track."""
        return len(self.annotations)

    def filter_segments_by_word_range(
        self, min_words: float | None, max_words: float | None
    ) -> tuple[TrackAnnotation, TrackAnnotation]:
        """Check if the track has valid annotations."""
        valid_segments = TrackAnnotation(self.track_id)
        no_valid_segments = TrackAnnotation(self.track_id)

        if min_words is None:
            min_words = 0
        if max_words is None:
            max_words = float("inf")

        for ann in self.annotations:
            if min_words <= ann["word_count"] <= max_words:
                valid_segments.annotations.append(ann)
            else:
                no_valid_segments.annotations.append(ann)

        return valid_segments, no_valid_segments
