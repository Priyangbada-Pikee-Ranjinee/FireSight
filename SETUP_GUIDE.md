# FireSight — setup guide

This gets the project running on your laptop. Part A is all you need for the demo and viva; Part B rebuilds every result from scratch.

## Part A — run the app (about 10 minutes, mostly downloading PyTorch)

1. Install **Python 3.12** from python.org (3.10 or 3.11 also work; **3.13 and newer do not**). On Windows, tick **"Add Python to PATH"** on the first installer screen. Having a newer Python installed as well is fine: the setup script picks 3.12 itself.
2. Get the code: `git clone https://github.com/Priyangbada-Pikee-Ranjinee/FireSight.git` (or **Code → Download ZIP** on GitHub and unzip it). Keep it somewhere simple, e.g. `C:\firesmoke`, not inside OneDrive.
3. **Windows:** double-click `setup_windows.bat` and wait until it says *Setup finished* and shows *Python 3.12.x*.
   **macOS / Linux:** in a terminal inside the folder run `./setup_mac_linux.sh`.
4. **Windows:** double-click `run_app_windows.bat`. The browser opens at http://127.0.0.1:5000.
   **macOS / Linux:** `source .venv/bin/activate && python app/server.py`, then open http://127.0.0.1:5000.
5. Try it:
   1. **Photo** tab → click a fire, a smoke and a normal sample photo, or drop your own JPG/PNG.
   2. **Samples** tab → "Real fire, hand-held", then "Printed fire, hand-held" (marked suppressed), then "Fire poster in a busy scene".
   3. **Webcam** tab → allow the camera, show a lighter flame, then a fire photo on your phone.
   4. **Stream** tab (optional) → OBS → MediaMTX → paste `rtmp://127.0.0.1:1935/live/fire`.
6. Open the notebook: run `.venv\Scripts\python.exe -m notebook notebooks/FireSmoke_DIP_Lab.ipynb` (Windows) or `.venv/bin/python -m notebook notebooks/FireSmoke_DIP_Lab.ipynb`. It is already executed, so every output is visible without re-running.

### If something goes wrong

1. **"python is not recognized"** → Python is not on PATH. Re-run the installer, choose *Modify*, tick *Add to PATH*.
2. **Torch install is very slow or fails** → install the CPU build first: `pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu`, then run `pip install -r requirements.txt` again.
3. **Port 5000 in use** (common on macOS) → `set PORT=5050` (Windows) or `PORT=5050 python app/server.py`, then open that port.
4. **"image SVM refitted from saved features"** in the console is normal: your scikit-learn version differs from mine, so the app retrains the SVM in a few seconds.
5. **Webcam blocked** → click the camera icon in the browser address bar and allow it; it only works on `127.0.0.1` / `localhost`.
6. **`No module named 'numpy._core._multiarray_umath'`** or *"Python 3.15"* in an error → the `.venv` was built with the wrong Python. Double-click `setup_windows.bat` again; it deletes `.venv` and rebuilds it with 3.12.
7. **PowerShell says "running scripts is disabled"** → you don't need to activate: run `.venv\Scripts\python.exe app\server.py` directly, or use Command Prompt (`cmd`) instead.
8. **"127.0.0.1 refused to connect"** → the server isn't running. Start it again and keep its window open.
9. **Lab PC without internet** → set it up on your laptop beforehand; the app itself needs no internet once installed (fonts fall back to Arial).

## Part B — rebuild the data and results (optional, 1–3 hours on a CPU)

Dataset links:

1. Images (fire / smoke / normal): https://github.com/DeepQuestAI/Fire-Smoke-Dataset (release `FIRE-SMOKE-DATASET.zip`)
2. Fire videos with flame boxes: https://github.com/steffensbola/furg-fire-dataset
3. Non-fire videos: https://github.com/intel-iot-devkit/sample-videos

Commands, from the project folder with the environment active:

```bash
python scripts/download_data.py            # all three datasets into data_raw/ (about 2 GB)

# image pipeline (the lab problem)
python scripts/build_images.py             # decode, dHash duplicate check, train/val/test split
python scripts/image_classical.py          # 55 DIP features, 6 classifiers, with/without CLAHE
python scripts/image_cnn.py                # fine-tune MobileNetV3-Small (about 6 min on CPU)
python scripts/image_report.py             # confusion matrices, stages, Grad-CAM, segmentation check
python scripts/save_img_svm.py             # SVM used by the web app

# video extension
python scripts/build_dataset.py && python scripts/make_split.py
python scripts/precompute.py && python scripts/build_ood.py
python scripts/precompute.py --glob "data/ood/ood_*.npz"
python scripts/make_gallery.py && python scripts/extract_features.py && python scripts/classical.py
python scripts/train.py --variant rgbdv --static-neg 0.25
python scripts/train.py --variant rgb
python scripts/evaluate.py && python scripts/ood_auroc.py && python scripts/make_paper_figs.py

# documents
python notebooks/build_lab_notebook.py
cd paper && node make_report.js && node make_viva.js
```

A GPU version for Kaggle or Colab is in `notebooks/firesight_kaggle_gpu.ipynb`.

## What is in the folder

1. `paper/CSE4462_FireSmoke_Lab_Report.docx`: the lab report (Task 3).
2. `paper/Viva_Prep_FireSmoke.docx`: viva questions, comparison tables, memory hooks, cram sheet.
3. `notebooks/FireSmoke_DIP_Lab.ipynb`: executed step-by-step notebook (Tasks 1 and 2).
4. `app/`: the FireSight web app. `fsd/`: all DIP code. `scripts/`: experiments.
5. `report_assets/figures` and `report_assets/tables`: every figure and number in the report.
6. `paper/FireSight_paper_draft.docx`: the research-paper draft on the video extension (for later).
