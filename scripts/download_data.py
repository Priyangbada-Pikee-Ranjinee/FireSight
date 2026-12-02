"""Download all three public datasets into data_raw/ (works on Windows, macOS, Linux; no git needed).
  python scripts/download_data.py"""
import os, sys, urllib.request, zipfile, shutil
SRC = {
    'fsimg': 'https://github.com/DeepQuestAI/Fire-Smoke-Dataset/releases/download/v1/FIRE-SMOKE-DATASET.zip',   # ~320 MB, images
    'furg': 'https://github.com/steffensbola/furg-fire-dataset/archive/refs/heads/master.zip',                     # ~1.2 GB, fire videos
    'intel': 'https://github.com/intel-iot-devkit/sample-videos/archive/refs/heads/master.zip',                    # ~0.5 GB, non-fire videos
}


def fetch(name, url):
    out = os.path.join('data_raw', name); z = out + '.zip'
    if os.path.isdir(out) and os.listdir(out): print(f'{name}: already there'); return
    os.makedirs('data_raw', exist_ok=True)
    if not os.path.exists(z):
        print(f'{name}: downloading {url}')
        def hook(b, bs, total):
            if total > 0: sys.stdout.write(f'\r  {min(100, b * bs * 100 // total)}%'); sys.stdout.flush()
        urllib.request.urlretrieve(url, z, hook); print()
    tmp = out + '_tmp'; zipfile.ZipFile(z).extractall(tmp)
    inner = [os.path.join(tmp, d) for d in os.listdir(tmp)]
    root = inner[0] if len(inner) == 1 and os.path.isdir(inner[0]) and name != 'fsimg' else tmp
    shutil.move(root, out) if root != tmp else os.rename(tmp, out)
    shutil.rmtree(tmp, ignore_errors=True); print(f'{name}: ready in {out}')


if __name__ == '__main__':
    which = sys.argv[1:] or list(SRC)
    for n in which: fetch(n, SRC[n])
