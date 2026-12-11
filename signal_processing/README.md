# CLIP2 sample construction

Scripts that turn annotated song lyrics into the listening-test samples:
binaural music excerpts with background noise and simulated hearing loss.

| Step | Script | What it does | Output |
|---|---|---|---|
| 1 | `../../../Downloads/Construction_CLIP2/signal_processing/step1_clean_annotations.py` | Keeps lyric segments of 5–10 words. Shorter consecutive segments (≤ 1 s apart) are joined if the result has 5–10 words. Removes repeated phrases and phrases that repeat a word more than twice. | `clip2_annotations.clean.json` |
| 2 | `../../../Downloads/Construction_CLIP2/signal_processing/step2_split_by_artist.py` | Splits segments 80/10/10 into train, valid and eval by artist. | `annotations.{train,valid,eval}.json` |
| 3 | `../../../Downloads/Construction_CLIP2/signal_processing/step3_generate_scenes.py` | For each segment, makes a no-loss, a mild and a moderate version. Each segment gets a random room, HRTF, head direction, loudspeaker pair and noise excerpt; each version gets an SNR of 5–15 dB and, with hearing loss, an audiogram from the same split. | `scenes_to_prolific.{set}.json` |
| 4 | `../../../Downloads/Construction_CLIP2/signal_processing/step4_create_listening_groups.py` | Arranges the scenes into listening-test groups of 100 items, the three versions of a segment in different groups. | `groups/groups_XXX.json` |
| 5 | `../../../Downloads/Construction_CLIP2/signal_processing/step5_render_audio.py` | Renders each scene: two loudspeakers in a room (MOTUS), decoded to the ears (SONICOM HRTF), noise added, MSBG hearing-loss simulation, level normalisation, 50 ms fades. | `wav/<group>/<track>.wav`, `metadata/` |

Run from this folder, e.g. `python step1_clean_annotations.py`, after setting
`root_path` in `../../../Downloads/Construction_CLIP2/signal_processing/conf/paths.yaml`. Environment: `uv sync --group dataset` at
the repository root.

**Input.** Step 1 reads one JSON list of lyric segments, annotated in Label
Studio. Each record has `track_id`, `phrase_id`, `ann_index` (position in the
song), `start`, `end` (seconds), `text`, `word_count`, `labels` (only
`Corrected` is kept), `artist`, `title` and `genre`.

**External data:** SONICOM HRTFs, MOTUS room impulse responses, a background
noise set, the BEEP dictionary (`data/beep-1.0`) and listener audiograms
(`data/audiograms/listeners.<set>.json`, Clarity format).

**Reproducibility.** Head direction and loudspeaker pair (step 3) are drawn with
`numpy.random`, which is not seeded; all other random choices are seeded from
the configs. The values used for CLIP2 are in the dataset metadata.
