#!/bin/bash
set -e
SRC=/tmp/bumper_full_vtp
DST="/mnt/c/code/2-cae/physicsnemo/examples/structural_mechanics/bumper_beam/data_full/vtk"  # only the Curator VTPs; data_full/compare_vtu is kept
rm -rf "$DST"
mkdir -p "$DST/train" "$DST/val" "$DST/test"

i=0
for f in $(ls "$SRC"/*.vtp | sort); do
  i=$((i+1))
  if [ "$i" -le 121 ]; then
    cp "$f" "$DST/train/"
  elif [ "$i" -le 126 ]; then
    cp "$f" "$DST/val/"
  else
    cp "$f" "$DST/test/"
  fi
done

echo "train: $(ls "$DST/train" | wc -l)"
echo "val:   $(ls "$DST/val" | wc -l)"
echo "test:  $(ls "$DST/test" | wc -l)"
