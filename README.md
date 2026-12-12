# A²RNet for long-term ship re-identification

Implementation of *A²RNet: Association-Aware Feature Reinforcement Network for Long-Term Ship Re-Identification*. Given a query image, A²RNet ranks gallery images to retrieve other sightings of the same ship. It learns from local ship structures, descriptions shared across sightings, and visual features from other views of the same ship. Retrieval uses images alone.

The `main` branch contains the paper configuration in [AAnet_D08/](AAnet_D08/). The earlier implementation is on [master](https://github.com/xiaodd1292/AANet/tree/master). [中文复现说明](AAnet_D08/README.md)

## Quick start

The reported runs used Ubuntu, Python 3.10.19, PyTorch 2.9.0 with CUDA 13.0, and one RTX 3090. In a Python 3.10 environment with a compatible NVIDIA driver, run:

```bash
git clone --branch main https://github.com/xiaodd1292/AANet.git
cd AANet/AAnet_D08
python -m pip install -r requirements.txt
python -m unittest discover -v
```

The unit tests run on CPU. Training and the training smoke check use CUDA. For a first run, use VesselReID: its training text features are bundled and its training split contains cross-camera observations. Set `DATA_ROOT` to the directory containing the rebuilt dataset folders. The loader verifies their file contents against the paper splits.

```text
DATA_ROOT/
└── VesslReID/
    ├── bounding_box_train/
    ├── query/
    └── bounding_box_test/
```

```bash
export DATA_ROOT=/path/to/rebuilt-datasets
python -u train.py train --dataset VesslReID --data-root "$DATA_ROOT"
python train.py evaluate --dataset VesslReID --data-root "$DATA_ROOT"
```

`train` runs a 20-step smoke check followed by a fresh 100-epoch training run. For a short installation check, use `smoke` in place of `train`. Repeating the training command resumes a compatible saved run. The final checkpoint is `runs_crosssham/VesslReID/full/model_final.pth`; the metrics are in `result.json` beside it. To evaluate a checkpoint saved elsewhere, pass `--checkpoint /path/to/model_final.pth` to `evaluate`. Add `--device cpu` for CPU evaluation.

## Data and training materials

Supply the rebuilt images for each dataset you run. The release includes the RegNet-Y-1.6GF ImageNet initialization in `weights/` and the training text tensors for `VesslReID` and `warship` in `materials/`. The trained retrieval checkpoint for each dataset is produced by the training command.

For the other three datasets, supply the matching `<dataset>.pt` training tensors in `materials/`, or use `--materials-dir` to point to a directory containing them. The following commands import the original caption annotations, verified caches and retry records, then train on the five datasets in sequence:

```bash
python -m data.prepare --dataset all --data-root "$DATA_ROOT" \
    --legacy-material-root /path/to/candidate5_masked_material \
    --retry-root /path/to/candidate5_sap_retry
python -u train.py train --dataset all --data-root "$DATA_ROOT"
```

The importer needs the original experiment assets, including `<dataset>_sap_v2_r1` annotation directories and the field-encoder record in `warship_sap_v2_r1/sap_fields_train_v1.pt`. Use the original experiment paths recorded by the retry process when rebuilding the partial-caption materials. Prepared tensors are portable with their corresponding image split. Missing captions mask semantic supervision for those images; the visual training losses still use them.

## Model and training

| Component | Role |
|---|---|
| Structural association mining (SAM) | Weights local center–surround contrast at three spatial scales to emphasize distinctive ship structures in the image descriptor. |
| Semantic association perception (SAP) | Uses the consensus of other same-ship captions and the orthogonal residual of the current caption as two training targets. |
| Temporal association reinforcement (TAR) | Compares an image with weighted identity centers built from other training images in the batch. |

The fixed recipe (`D08`) alternates SAP and TAR during epochs 1–59 and applies both from epoch 60. The final configuration (`crosssham`, called `crosscam` in the experiment logs) also perturbs a training feature toward another same-ship image from a different camera group when an eligible partner is present. The seed is 2026. The final model averages parameters from epochs 60–100 and recalibrates batch normalization using the epoch-100 training inputs. Allow approximately 11.1 GB of temporary disk space for those inputs on VesselReID.

## Reported results

Each row comes from a separate training run on the corresponding dataset. Metrics are percentages. Use the exact CLI names in the second column for both training and evaluation.

| Dataset | CLI name | Valid queries | mAP | Rank-1 |
|---|---|---:|---:|---:|
| CMShipReID | `CMshipReID` | 92 | 75.20 | 96.74 |
| Sub-MARVEL | `ship_datasets` | 99 | 68.13 | 87.88 |
| ShipReID-2400 | `ShipReID-2400` | 875 | 21.23 | 25.26 |
| VesselReID | `VesslReID` | 1,292 | 73.77 | 80.73 |
| Warship | `warship` | 140 | 69.74 | 83.57 |

The equal-dataset mean mAP is **61.61%**. Weighting by the 2,498 valid queries gives **54.97%**. On Warship, every training identity belongs to a single camera group; the cross-camera term therefore contributes zero, and the table uses the verified D08 result. The evaluation excludes gallery images sharing both the identity and the camera group of the query.

The image encoder builds on [NIReID](https://github.com/xiaolai-sqlai/NIReID) and uses the [torchvision RegNet-Y-1.6GF weights](https://download.pytorch.org/models/regnet_y_1_6gf-b11a554e.pth).
