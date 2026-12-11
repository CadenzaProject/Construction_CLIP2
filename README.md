# Scripts for the Construction of the CLIP2 Dataset

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25086662.svg)](https://doi.org/10.5281/zenodo.25086662)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue.svg)](pyproject.toml)
[![pyclarity](https://img.shields.io/badge/pyclarity-0.9.0-blue.svg)](https://github.com/claritychallenge/clarity)
[![Cadenza](https://img.shields.io/badge/Cadenza-Challenge-red.svg)](https://cadenzachallenge.org/)
[![Dataset](https://img.shields.io/badge/dataset-CC%20BY--NC%204.0-green.svg)](https://doi.org/10.5281/zenodo.24970974)
[![Paper DOI](https://img.shields.io/badge/DOI-PAPER_DOI-blue.svg)](https://doi.org/PAPER_DOI)

Code accompanying the CLIP2 dataset for the Second Cadenza Lyric Intelligibility
Prediction Challenge. The repository is organised by the stage of the work
described in the paper:

| Folder | Paper section | Status |
|---|---|---|
| [`signal_processing`](signal_processing/) | Sample processing | Available |
| [`text_processing`](text_processing/) | Computing intelligibility scores | Available |
| [`baseline`](baseline/) | Baseline system | Available |

Each folder has its own README with usage instructions.

## Installation

One `pyproject.toml` and `uv.lock` at the root hold two environments, which
need different versions of numpy, pandas and torch and are never installed
together. With [uv](https://docs.astral.sh/uv/) and Python 3.11–3.13:

```bash
uv sync --group dataset    # signal_processing/ and text_processing/
uv sync --group baseline   # baseline/
```

## Data

The CLIP2 dataset is available on Zenodo under CC BY-NC 4.0:
[doi:10.5281/zenodo.24970974](https://doi.org/10.5281/zenodo.24970974).
It is not included in this repository.

## Notes on the released dataset

- The `unprocessed` signal of each item is the no-loss rendering of the same
  excerpt, not the original song.
- Word scores compare pronunciations, so homophones count as correct.

## Citation

The dataset and its construction are described in:

> G. Roa-Dabike, T. J. Cox, M. A. Akeroyd, S. Bannister, B. Fazenda, J. Firth,
> S. Graetzer, A. Greasley, R. R. Vos, W. M. Whitmer and J. P. Barker,
> "Descriptor: The Second Cadenza Lyric Intelligibility Prediction Dataset
> (CLIP2)," *IEEE Data Descriptions*, in press.

```bibtex
@article{roadabike_clip2,
  author  = {Roa-Dabike, Gerardo and Cox, Trevor J. and Akeroyd, Michael A. and
             Bannister, Scott and Fazenda, Bruno and Firth, Jennifer and
             Graetzer, Simone and Greasley, Alinka and Vos, Rebecca R. and
             Whitmer, William M. and Barker, Jon P.},
  title   = {Descriptor: The Second Cadenza Lyric Intelligibility Prediction Dataset ({CLIP2})},
  journal = {IEEE Data Descriptions},
}
```

To cite this code, use the metadata in [`CITATION.cff`](CITATION.cff) or the
"Cite this repository" button on GitHub. Each release is archived on Zenodo
with its own DOI.

This work was supported by the Engineering and Physical Sciences Research
Council (EPSRC), grant EP/W019434/1.

## Licence

MIT. See [`LICENSE`](LICENSE).
