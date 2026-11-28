# Traffic Sign Recognition for Autonomous Vehicles — YOLO26 + CNN on GTSRB

ARTI 502 (Deep Learning) final project, Imam Abdulrahman Bin Faisal University.
Topic 3: *Traffic Sign Recognition for Autonomous Vehicles* (models: YOLO and CNN; dataset: GTSRB).

Team (Group 3): Ali Mohammed AlYousef, Hamza Hashem ALSihati, Ahmed Mohammed Aljumaia, Adam Ibrahim Alzaki,
Ahmed Murad Alshowaikhat. Instructor: Dr. Ito Wasito.

## Results on the official GTSRB test set (12,630 images)

| Model | Accuracy | Notes |
|---|---|---|
| TSR-CNN (proposed, 332 k parameters) | 99.67 % | ~1 ms per sign on a 2-core CPU |
| YOLO26n + TSR-CNN pipeline | 99.55 % | boxes predicted by YOLO26n, ~112 FPS |
| YOLO26n-cls (transfer learning) | 97.74 % | ImageNet pretrained |
| YOLO26n detector (class of top box) | 97.41 % | mAP@0.5 = 98.4 % |
| LeNet-5 (baseline) | 95.29 % | |

## Repository layout

| Path | Content |
|---|---|
| `traffic_sign_recognition.ipynb` | the whole pipeline in one notebook, in run order: data preparation (ROI crops, track-based train/validation split, YOLO folders), dataset statistics, LeNet-5 and TSR-CNN (PyTorch), one-factor-at-a-time hyper-parameter search, final models and input ablations, feature-halving study, YOLO26n-cls and YOLO26n detector (Ultralytics), evaluation (test metrics, bootstrap CIs, McNemar tests, pipeline, ROC/AUC), all report figures |
| `results/` | trained weights, JSON results, predictions, tables |
| `figures/`, `logs/` | figures and training logs |

## Reproduce (a CPU is enough)

Open `traffic_sign_recognition.ipynb` in Google Colab and run all cells in order. The first cell installs
Ultralytics, clones the GTSRB mirror into `data/gtsrb` and downloads the YOLO26 weights into `work/`.

Run it once, top to bottom, on a fresh runtime with an empty working folder: the search reuses any run JSON
already in `results/search/`, later cells use values left in memory by earlier ones, and the data-preparation
and YOLO cells fail if re-run (their symlinks already exist).
Seed 42 for the split and all training. Hardware used: 2-core Intel Xeon CPU, 7 GB RAM, no GPU.

## Data

GTSRB: Stallkamp et al., *Neural Networks* 32 (2012) 323–332, https://doi.org/10.1016/j.neunet.2012.02.016.
Official archive: https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/published-archive.html. Mirror used: https://github.com/parhamzm/German-Traffic-Signs-Dataset-GTSRB
