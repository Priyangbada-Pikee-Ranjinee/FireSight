#!/bin/bash
# Sequential training queue for the ablation table (CPU-friendly).
cd "$(dirname "$0")/.."
while pgrep -f "train.py --variant rgbdv$" >/dev/null; do sleep 10; done
for args in "--variant rgb" "--variant rgbd" "--variant dv" "--variant rgbdv --no-gmc" "--variant rgbdv --no-pretrain"; do
  n=$(echo $args | tr -d ' -'); python3 scripts/train.py $args > logs/train_$n.log 2>&1
done
echo QUEUE_DONE > logs/queue.done
