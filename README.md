# Certified region confidentiality for medical images

Code accompanying the article *Certified region confidentiality for medical images: composing
conformal risk control with tile-wise authenticated encryption* (I. Arioua, S. Hraoui,
H. El Fadili).

The code calibrates the margin around a predicted lesion mask by conformal risk control (with a
fallback to full encryption), protects every 16x16 tile of an MRI volume with AES-256-GCM under
keys derived by HKDF-SHA-256 from two class keys, binds the tiles to the DICOM header with a
signed (Ed25519) Merkle root, and reproduces all experiments of the paper.

## Data

Medical Segmentation Decathlon, Task 01 (brain tumour, BraTS-derived), downloaded automatically
by the scripts from the public MSD mirror. With seed 0, 200 volumes train the segmentation model
and the other 284 are used for calibration and testing.

## Requirements

Python 3.10+ and a CUDA GPU for the segmentation model (any recent NVIDIA GPU; the experiments
were run on Kaggle notebooks with a T4).

    pip install -r requirements.txt

## Scripts and the parts of the paper they reproduce

Script comments and console output are in French; the paper is in English.

| Script | Paper | Output folder |
|---|---|---|
| `scripts/test_marge_conforme.py` | Sec. 7.2 (Q1), validity of the calibrated margin; trains the U-Net | `resultats_etape2/` |
| `scripts/test_robustesse_marge.py` | Sec. 7.3 (Q2), preliminary runs with weaker models | `resultats_etape2b/` |
| `scripts/test_sous_segmentation.py` | Sec. 7.2-7.3, Table 3, Figs. 2-3 (five segmentation scenarios) | `resultats_etape2c/` |
| `scripts/high_probability_calibration.py` | Sec. 7.2, Table on the high-probability (RCPS) variant | console |
| `scripts/test_chiffrement_tuiles_v2.py` | Sec. 7.4 (Q3): construction, correctness, cost, distinguishers, tampering, Fig. 4 | `resultats_etape3b/` |
| `scripts/test_ablation_autonome.py` | Sec. 7.5 (Q4): tile size and protection rule | `resultats_etape4/` |
| `scripts/test_comparaison_etat_art.py` | Comparison with box-based and fixed-margin strategies | `resultats_etape5/` |
| `figures/make_figs.py` | Figs. 2-3 and Table 3 from the statistics of `test_sous_segmentation.py` | current folder |

Typical use:

    python scripts/test_sous_segmentation.py --data_root /tmp/data
    python scripts/high_probability_calibration.py resultats_etape2c/stats_sous_segmentation.npz
    python figures/make_figs.py resultats_etape2c/stats_sous_segmentation.npz
    python scripts/test_chiffrement_tuiles_v2.py --data_root /tmp/data --r_hat 4

## Notes

* The DICOM identifiers in the header are simulated; the code does not write DICOM files.
* Results may differ slightly from the paper when the U-Net is retrained, because GPU training
  is not bit-for-bit deterministic.

## Licence

MIT (see `LICENSE`).
