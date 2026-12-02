# FireSight — fire and smoke detection with digital image processing

**CSE 4462 open-ended lab.** Classifies photos as **fire, smoke or normal** with a classical DIP pipeline
(CLAHE + median → YCbCr fire and grey-texture smoke segmentation → morphology and connected components →
55 colour/shape/texture/frequency features → minimum-distance, Bayes, k-NN, SVM, random forest, MLP) and a
fine-tuned CNN, and extends the same ideas to video to tell real flames from pictures of flames.
**Start here: `SETUP_GUIDE.md`.**

Datasets: [DeepQuestAI Fire-Smoke-Dataset](https://github.com/DeepQuestAI/Fire-Smoke-Dataset) (images),
[Furg-Fire-Dataset](https://github.com/steffensbola/furg-fire-dataset) and
[Intel sample videos](https://github.com/intel-iot-devkit/sample-videos) (video).

---

Video fire detection that uses **temporal frame-delta preprocessing** (a temporal high-pass filter with
SIFT-based global-motion compensation), a lightweight **early-fusion MobileNetV3-Small**, **synthetic
static-fire negatives**, and a **long-baseline motion gate** so that printed or displayed-still fire imagery
does not raise alarms. Includes a full classical-DIP pipeline and baselines mapped to the CSE4462 syllabus,
a scene-grouped evaluation protocol, an out-of-distribution (OOD) benchmark, Grad-CAM localisation and a
web app.

## Quick start (inference + web app, CPU is fine)

```bash
pip install -r requirements.txt
python app/server.py            # open http://127.0.0.1:5000
```
The trained weights (`ckpts/rgbdv_sn.pt`, ~6 MB) and `ckpts/deploy_config.json` ship with the repo.
In the app: pick a sample clip, upload a video, use your webcam (try a phone photo of fire), or paste an
RTMP/RTSP URL (OBS → MediaMTX → `rtmp://127.0.0.1:1935/live/fire`).

## Reproduce everything (≈2 h on 2 CPU cores, ≈30 min on a Kaggle T4)

```bash
git clone --depth 1 https://github.com/steffensbola/furg-fire-dataset  data_raw/furg
git clone --depth 1 https://github.com/intel-iot-devkit/sample-videos  data_raw/intel
python scripts/build_dataset.py --raw data_raw   # 10 fps, 256x144, per-frame labels + boxes
python scripts/make_split.py                     # scene-grouped split + 5 CV folds (asserts no overlap)
python scripts/precompute.py                     # gray + SIFT/RANSAC global motion per frame
python scripts/build_ood.py                      # OOD benchmark from TEST scenes only
python scripts/precompute.py --glob 'data/ood/ood_*.npz'
python scripts/make_gallery.py                   # DIP figures F-P1..F-P12
python scripts/extract_features.py               # hand-crafted features
python scripts/classical.py                      # rules / min-distance / Bayes / RF / MLP
python scripts/train.py --variant rgbdv --static-neg 0.25   # ours
python scripts/train.py --variant rgb                         # RGB-only baseline (+ other ablations)
python scripts/evaluate.py                       # T-MAIN, T-OOD, T-LOC, T-GATE, figures, deploy config
python scripts/cv_report.py                      # 5-fold scene-grouped CV (after --fold k runs)
python scripts/benchmark.py                      # params, MACs, latency
python scripts/make_samples.py                   # demo clips for the app
```
GPU: `notebooks/firesight_kaggle_gpu.ipynb` runs the same pipeline with larger epochs.

## Layout
| Path | What it is |
|---|---|
| `fsd/dip_ops.py` | All classical operators, each mapped to a syllabus week (`SYLLABUS_MAP`) |
| `fsd/window.py` | The 7-channel temporal window (RGB, Δ1, Δ2, Δ4, variance) and the gate statistic |
| `fsd/model.py` | MobileNetV3-Small with stem inflated to 7 channels + Grad-CAM |
| `fsd/features.py` | 16 hand-crafted descriptors from segmentation (colour ∧ motion → morphology → CCA) |
| `fsd/metrics.py` | Frame, event (time-to-alarm, false alarms/h) and OOD metrics, hysteresis smoothing |
| `fsd/pipeline.py` | Streaming detector used by the app (same preprocessing as training) |
| `scripts/` | Data, training, evaluation, figures |
| `app/` | Flask web app |
| `report_assets/` | Every figure (F-*) and table (T-*) used in the paper |

## Data and licences
* Furg-Fire-Dataset — Steffens, Rodrigues & Botelho, LARS 2015; see the repository licence.
* Intel IoT DevKit sample-videos — Apache-2.0.
* MobileNetV3-Small ImageNet weights — d-li14/mobilenetv3.pytorch (MIT), vendored in `fsd/` and `weights/`.

## Known limitations (measured, see T-OOD)
Fire video replayed on a screen really moves, so motion cues cannot reject it. Steam/fog and smoke-only
scenes are not covered by the training labels (Furg annotates flames only). Test set is small (7 scenes);
use the 5-fold CV table for headline numbers.
