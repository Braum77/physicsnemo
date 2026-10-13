#!/bin/bash
set -e
SRC=/tmp/bumper_val_vtp
DST=/mnt/c/code/2-cae/physicsnemo/examples/structural_mechanics/crash/data_val
rm -rf "$DST"
mkdir -p "$DST/train" "$DST/val" "$DST/test"

# 20 runs -> 14 train / 3 val / 3 test (deterministic split by sorted filename)
i=0
for f in $(ls "$SRC"/*.vtp | sort); do
  i=$((i+1))
  if [ "$i" -le 14 ]; then
    cp "$f" "$DST/train/"
  elif [ "$i" -le 17 ]; then
    cp "$f" "$DST/val/"
  else
    cp "$f" "$DST/test/"
  fi
done

echo "train: $(ls "$DST/train" | wc -l)"
echo "val:   $(ls "$DST/val" | wc -l)"
echo "test:  $(ls "$DST/test" | wc -l)"
