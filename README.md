# FireSight — fire and smoke detection with digital image processing

**CSE 4462 Digital Image Processing Lab, open-ended lab, ULAB.**
Group: Priyangbada Pikee Ranjinee (233014097), Muhammad As-Adur Rahman Sajid (233014037),
Abu Bakor Siddiq (233014151), Shahriar Tanveer (233014009). Lecturer: Dewan Ahmed Muhtasim.

Classifies photos as **fire, smoke or normal** with a classical DIP pipeline
(CLAHE + median → YCbCr fire and grey-texture smoke segmentation → morphology and connected components →
55 colour/shape/texture/frequency features → minimum-distance, Bayes, k-NN, SVM, random forest, MLP) and a
fine-tuned MobileNetV3-Small CNN, and extends the same ideas to video to tell real flames from pictures of flames.

## Results

| | Result |
|---|---|
| CNN (MobileNetV3-Small), 294 duplicate-free test images | **96.9%** accuracy, macro-F1 0.969 |
| CNN on the official 300-image test set | **96.7%** (dataset authors' ResNet50: 85.0%) |
| Best classical pipeline (SVM on 55 DIP features) | 80.6% |
| CLAHE + median preprocessing | improved 5 of 6 classical classifiers |
| Video motion gate | printed-fire clips that alarm: 83% → 0%; 98.1% of real-fire frames kept |
| Speed on a 2-core CPU | 0.15 s per photo; 24.2 fps for video |

**Try it without installing anything:**
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Priyangbada-Pikee-Ranjinee/FireSight/blob/main/notebooks/FireSight_Live_Demo.ipynb)
— click **Runtime → Run all**; after 2–3 minutes the last cell prints a public link to the full app.

Report: `paper/CSE4462_FireSmoke_Lab_Report.docx` · Notebook: `notebooks/FireSmoke_DIP_Lab.ipynb`

Datasets: [DeepQuestAI Fire-Smoke-Dataset](https://github.com/DeepQuestAI/Fire-Smoke-Dataset) (images),
[Furg-Fire-Dataset](https://github.com/steffensbola/furg-fire-dataset) and
[Intel sample videos](https://github.com/intel-iot-devkit/sample-videos) (video).

## Quick start (CPU is fine)

Needs **Python 3.10, 3.11 or 3.12** (3.13 and newer do not have all packages yet).

**Windows:** double-click `setup_windows.bat` once, then `run_app_windows.bat`. Or by hand:

```bat
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe app\server.py
```

**macOS / Linux:** `./setup_mac_linux.sh`, then `.venv/bin/python app/server.py`.

Open http://127.0.0.1:5000 and keep the terminal window open. Full instructions: `SETUP_GUIDE.md`.

In the app: upload a photo (class, probabilities, Grad-CAM and every processing stage), pick a sample clip,
upload a video, use your webcam (try a phone photo of fire), or paste an RTMP/RTSP URL
(OBS → MediaMTX → `rtmp://127.0.0.1:1935/live/fire`). The trained weights ship with the repo in `ckpts/`.

---

## Video extension

Video fire detection that uses **temporal frame-delta preprocessing** (a temporal high-pass filter with
SIFT-based global-motion compensation), a lightweight **early-fusion MobileNetV3-Small**, **synthetic
static-fire negatives**, and a **long-baseline motion gate** so that printed or displayed-still fire imagery
does not raise alarms. Includes a scene-grouped evaluation protocol, an out-of-distribution (OOD) fake-fire
benchmark and Grad-CAM localisation.

## Reproduce everything (≈2 h on 2 CPU cores, ≈30 min on a Kaggle T4)

See `SETUP_GUIDE.md` Part B for the image pipeline. For the video extension:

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
| `fsd/img_features.py` | Image pipeline: preprocessing, fire and smoke masks, the 55 features, stage images |
| `fsd/window.py` | The 7-channel temporal window (RGB, Δ1, Δ2, Δ4, variance) and the gate statistic |
| `fsd/model.py` | MobileNetV3-Small with stem inflated to 7 channels + Grad-CAM |
| `fsd/features.py` | Hand-crafted video descriptors from segmentation (colour ∧ motion → morphology → CCA) |
| `fsd/metrics.py` | Frame, event (time-to-alarm, false alarms/h) and OOD metrics, hysteresis smoothing |
| `fsd/pipeline.py` | Streaming detector used by the app (same preprocessing as training) |
| `scripts/` | Data, training, evaluation, figures |
| `app/` | Flask web app |
| `notebooks/` | Executed lab notebook and the Kaggle/Colab GPU notebook |
| `paper/` | Lab report and its generator scripts |
| `report_assets/` | Every figure (F-*) and table (T-*) used in the report |

## Data and licences
* DeepQuestAI Fire-Smoke-Dataset — see the repository licence.
* Furg-Fire-Dataset — Steffens, Rodrigues & Botelho, LARS 2015; see the repository licence.
* Intel IoT DevKit sample-videos — Apache-2.0.
* MobileNetV3-Small ImageNet weights — d-li14/mobilenetv3.pytorch (MIT), vendored in `fsd/` and `weights/`.

## Scope and next steps
Evaluation uses public web photos; CCTV, night and infrared footage are the next step. Fire video replayed
on a screen really moves, so motion cues cannot reject it (screen-edge and moiré cues are planned).
Steam, fog and smoke-only video are not covered by the video labels (Furg annotates flames only).
The video test set is 7 scenes, so the 5-fold scene-grouped CV table is also reported.
