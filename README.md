# Cross-modality transfer of an ultrasound foundation model to parotid MRI segmentation

Code accompanying the manuscript

> **Cross-Modality Transfer for Parotid MRI Segmentation: Internal and External Performance of Frozen versus Partially Fine-Tuned Ultrasound Foundation Model Encoders**
> Dhafer G. Honi, Laszlo Szathmary — University of Debrecen

The whole study is in one notebook: **`TL_UltraSam_Parotid_Full_Pipeline.ipynb`**. It runs from data preparation to the figures of the paper. Each section starts with a description of its purpose, inputs, outputs and the part of the paper it supports.

## Study overview

UltraSam is a Segment Anything (SAM ViT-B) model pretrained on ultrasound. We transfer it to whole-parotid segmentation on 2D MRI and compare:

* **Model 1: prompted TL-UltraSam.** Reference-derived boxes are given as prompts. Because the boxes come from the reference, this is an internal upper bound and not a deployable model.
* **Model 2: automatic UltraSam.** Image only, with a dense head. Three variants: `frozen` encoder, `partial` (last four ViT blocks fine-tuned) and `partial_detail`.
* **Model 3: nnU-Net v2.** A local 2D baseline trained from scratch and early-stopped.

All models are trained on a leakage-controlled, group-level split of an internal collection. The image-only models are then tested **without retraining** on the public **HaN-Seg** dataset: 41 patients, with CT parotid contours propagated to T1-weighted MRI. Post hoc analyses examine why the frozen encoder transfers best externally. They cover seeds, LP-FT, WiSE-FT interpolation, a frozen generic SAM control and test-time augmentation.

## Notebook structure

| § | Section | Paper |
|---|---|---|
| 0 | Pipeline controller (paths, resume mechanism) | — |
| 1 | Internal data, target definition, leakage-controlled split | §3.2–3.4 |
| 2 | Model 1: prompted TL-UltraSam and its qualitative figures | §3.8 |
| 3 | Model 2: automatic UltraSam (three variants) | §3.6 |
| 4 | Model 3: nnU-Net v2 (separate environment) | §3.7 |
| 5 | Internal statistics (Wilcoxon/Holm, matched HD95, size, post-processing) | §4.1 |
| 6 | External validation on HaN-Seg | §3.9, §4.2 |
| 7 | Post hoc analyses of encoder adaptation | §3.10, §4.3 |
| 8 | External figures (error patterns, systematic qualitative examples) | §4.2, §4.5 |
| 9 | Summary of the key results, read from the result files | — |

## Resuming and re-running

Expensive cells begin with a line such as:

```python
%%section m2 --stage model2_training --skip-if "all((OUTPUT/v/'best.pt').is_file() for v in VARIANTS)"
```

* **Isolation.** Each experiment keeps its own namespace (`m1`, `m2`, `ext`, `addon`, …). Variables such as `SEED` or `OUTPUT` therefore never leak between experiments.
* **Skipping.** If the outputs named in `--skip-if` exist, the cell is skipped and the saved results are reused. Running the notebook top to bottom on a finished project therefore takes minutes rather than days.
* **Forcing.** To repeat a stage, put its name in `FORCE` in Section 0, for example `FORCE = {"model2_training"}`.
* Registration and inference on HaN-Seg also resume per case and per model.

Approximate GPU time on an RTX 4070 Laptop (8 GB):

| Stage | Time |
|---|---|
| Model 1 | ≈ 7 h |
| Model 2 (three variants) | ≈ 6 h |
| nnU-Net | ≈ 5 h |
| HaN-Seg inference | ≈ 1 h |
| Post hoc analyses | ≈ 5 h |

## Requirements

* Windows or Linux with one CUDA GPU (≥ 8 GB).
* Conda environment **`UltraSam`**, used as the notebook kernel:
  * Python 3.8, PyTorch 2.0.1 + CUDA 11.8, MMEngine / MMCV 2.x, MMDetection 3.3.
  * The official [UltraSam repository](https://github.com/CAMMA-public/UltraSam) and its checkpoint.
  * `SimpleITK`, `scikit-image`, `opencv-python`, `pandas`, `scipy`, `matplotlib`, `nibabel`, `pycocotools`.
* Conda environment **`nnunet-parotid`** with `nnunetv2==2.5.1`. Section 4 runs the nnU-Net code in this environment automatically.
* Paths are set once in Section 0 (`PROJECT`, `ULTRA_ENV`, `NN_ENV`).

## Data

* **Internal MRI collection.** Not publicly available because of institutional restrictions (see Data Availability in the paper). The notebook expects matched image/mask PNG pairs in the project folder.
* **HaN-Seg.** Public: Podobnik et al., *Med. Phys.* 2023, [Zenodo 7442914](https://zenodo.org/records/7442914). Section 6 downloads it and verifies its contents.

## Reproducibility records

The pipeline writes:

* the split file and the leakage audit;
* SHA-256 digests of all checkpoints, prepared HaN-Seg volumes and the external slice manifest;
* the registration audit and montages;
* the time-stamped post hoc protocol (`addon_protocol.json`). It is written once and never overwritten.

All evaluated configurations are reported, including those that performed worse.

## Citation

If you use this code, please cite the paper (citation to be added on publication).
