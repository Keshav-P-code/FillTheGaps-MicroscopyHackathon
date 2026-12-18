# Data (not included)

The Challenge 1.2 images are not redistributed in this repository. Authorized participants can obtain them from the Microscopy Hackathon organizers.

Place all 590 files flat in a subfolder `data/Images/`, with their original file names. The split rules in `src/ftg/data.py` work from file names only:

| Group | File pattern | Size | Split |
|---|---|---|---|
| A | `2020-06-*.gwy16bit.png` (uint16) | 200 × 300 | sessions A1, A3 dev; A2 calibration; A4 test |
| B | `2022-*.tiff` | 256 × 256 | never evaluated |
| C | `NNN.gwy (2).tiff` | 200 × 300 | dev |
| D | `NNN.gwy.tiff` | 200 × 300 | calibration |
| E | `NN.gwy.tiff` | 256 × 256 | test |

Then build the manifest: `PYTHONPATH=src python scripts/e01_make_manifest.py`.
