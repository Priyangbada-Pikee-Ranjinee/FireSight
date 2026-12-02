#!/bin/bash
cd "$(dirname "$0")/.."
while [ ! -f logs/sn.done ]; do sleep 10; done
python3 scripts/train.py --variant rgbd > logs/train_rgbd_rerun.log 2>&1
python3 scripts/train.py --variant rgb > logs/train_rgb_rerun.log 2>&1
for k in 0 1 2 3 4; do
  python3 scripts/train.py --variant rgbdv --static-neg 0.25 --fold $k --epochs 4 > logs/cv_rgbdv_sn_f$k.log 2>&1
  python3 scripts/train.py --variant rgb --fold $k --epochs 4 > logs/cv_rgb_f$k.log 2>&1
done
echo done > logs/final.done
