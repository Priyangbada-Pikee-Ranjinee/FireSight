#!/bin/bash
cd "$(dirname "$0")/.."
while [ ! -f logs/queue.done ]; do sleep 10; done
python3 scripts/train.py --variant rgbdv --static-neg 0.25 > logs/train_rgbdv_sn.log 2>&1
python3 scripts/train.py --variant rgb --static-neg 0.25 > logs/train_rgb_sn.log 2>&1
echo done > logs/sn.done
