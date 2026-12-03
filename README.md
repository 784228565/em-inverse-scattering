# Single-Transmitter Electromagnetic Inverse Scattering based on Field Continuation and Local Inversion

Official implementation of the paper *"Single-Transmitter Electromagnetic Inverse Scattering based on Field Continuation and Local Inversion"* (F2N-N2P Net).

A deep-learning framework for electromagnetic inverse scattering: predicting the total field in the
region of interest (ROI) and the current distribution from incident and scattered field data.

## Models

| File | Description |
|---|---|
| `field_synthesis_model.py` | Predicts the total field `E_tot` in the ROI from the incident field `E_inc` and far-field scattered field `E_s` |
| `improved_current_prediction_model.py` | Predicts the current distribution from the in-domain scattered field (`E_s_domain = E_tot - E_inc`); sparsity loss + adaptive post-processing; improved U-Net; normalization consistent with the field-synthesis model for end-to-end integration |
| `refinement_model.py` | Refinement stage for prediction quality |
| `train_model.py` | Training pipeline for the field-synthesis model |
| `train_current_prediction.py` | Training pipeline for the current-prediction model |
| `train_refinement_model.py` | Training pipeline for the refinement model |

## Forward Solver

| File | Description |
|---|---|
| `forward_models/mom.py` | GPU-accelerated 2D Method of Moments (MoM) forward solver: computes incident / scattered / total fields via the Hankel-function Green's function. Used for dataset generation (note: requires a `config.py` providing simulation parameters such as frequency, grid number, and sensor positions; depends on `cupy` for GPU acceleration) |

> The dataset generation pipeline is adapted from the method of [Imaging-Interiors](https://github.com/luo-ziyuan/Imaging-Interiors.git) (Luo et al., ECCV 2024). We thank the authors for open-sourcing their implementation.

## Data format

- Far-field scattered field `E_s`: `(N_rec, N_inc)` → `E_s_real.npy`, `E_s_imag.npy`
- Total field `E_tot_full`: `(2, 64, 64, N_inc)` → `E_tot_full_64x64.npy`
- Incident field `E_inc`: `(4096, N_inc)` → `E_inc_real.npy`, `E_inc_imag.npy`

Place datasets under `./data/` (training scripts resolve data directories relative to the repo root).

## Dataset

The full training / testing dataset is hosted on Google Drive:

https://drive.google.com/drive/folders/10K1Owegfrv0Gr1ox3DYQRbclVGfhVQ2K?usp=drive_link

Download and place the files under `./data/` as described in the Data format section.

## Requirements

- Python 3.9+
- PyTorch, NumPy, Matplotlib, tqdm
- CUDA optional (CPU fallback supported)

## Usage

```bash
python train_model.py               # field-synthesis model
python train_current_prediction.py  # current-prediction model
python train_refinement_model.py    # refinement model
```

## Authors

- **Junting Wu** ([@784228565](https://github.com/784228565))
- **Luojia Wang**

## License

MIT — see [LICENSE](LICENSE).
