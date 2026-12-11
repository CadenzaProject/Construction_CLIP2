# Scripts for the Construction of the CLIP2 Dataset

Code accompanying the CLIP2 dataset for the Second Cadenza Lyric Intelligibility
Prediction Challenge. The repository is organised by the stage of the work
described in the paper:

| Folder | Paper section | Status |
|---|---|---|
| [`signal_processing`](signal_processing/) | Sample processing | Available |
| [`text_processing`](text_processing/) | Computing intelligibility scores | Available |
| [`baseline`](baseline/) | Baseline system | Available |

Each folder has its own README with installation and usage instructions.

## Notes on the released dataset

- The `unprocessed` signal of each item is the no-loss rendering of the same
  excerpt, not the original song.
- Word scores compare pronunciations, so homophones count as correct.

## Citation

If you use this code, please cite it using the metadata in
[`CITATION.cff`](../../Downloads/Construction_CLIP2/CITATION.cff), or use the "Cite this repository" button on
GitHub. Each release is archived on Zenodo with its own DOI.

## Licence

MIT. See [`LICENSE`](LICENSE).
