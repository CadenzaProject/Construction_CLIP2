# CLIP2 intelligibility scores

Scripts that score the listening-test responses against the lyrics.

| Step | Script | What it does | Output |
|---|---|---|---|
| 1 | `../../../Downloads/Construction_CLIP2/text_processing/step1_make_prompts.py` | Normalises each lyric segment into the prompt used for scoring. | `annotations/clip2_annotations.clean.json` |
| 2 | `../../../Downloads/Construction_CLIP2/text_processing/step2_score_responses.py` | Normalises each typed response and scores it against the prompt at word and phoneme level. | `metadata/CLIP2.samples.csv` |
| 3 | `../../../Downloads/Construction_CLIP2/text_processing/step3_filter_participants.py` | Removes participants who answered "xxx" (could not hear) unusually often on no-loss items: one-sided binomial test against the overall rate (976 / 13,906), p < 0.005. | `..._participant_filtered.csv` |
| 4 | `../../../Downloads/Construction_CLIP2/text_processing/step4_keep_rated_items.py` | Keeps items with at least 3 ratings (valid, eval) or 1 rating (train). | `CLIP2.data.csv` |

Run from this folder, e.g. `python step2_score_responses.py`, with the
environment from `signal_processing/`.

## Scoring

1. **Normalisation** (`../../../Downloads/Construction_CLIP2/text_processing/tools/text_cleaner.py`): spelling fixes
   (`input/spelling_corrections`, which also maps every "xxx" answer to empty),
   numbers to words, punctuation removed, accepted alternatives
   (`input/alternative_words.csv`) and contractions expanded
   (`input/contractions.csv`).
2. **Pronunciation**: each word is looked up in BEEP plus
   `../../../Downloads/Construction_CLIP2/text_processing/input/g2p/beep_extension`, which holds pronunciations for words missing from
   BEEP, predicted with a Phonetisaurus model trained on BEEP.
3. **Word score**: prompt and response are aligned with jiwer by
   **pronunciation**, so homophones count as correct. The best-matching
   alternative is kept. `correctness = hits / words in the prompt`.
4. **Phoneme score**: the same, on the phonemes of the best word alignment.

The released `correctness` is the mean over listeners.

## Input

The Prolific exports are not published (they contain participant IDs). Each is
a CSV with one row per response: `Gcode` (group), `signalfilename`
(e.g. `T05.flac`), `feedbackBox` (typed response), `participant_id`,
`timestamp`. Steps 1–2 also read the annotations and per-group metadata from
`signal_processing/`.
