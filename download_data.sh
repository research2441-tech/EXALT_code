#!/usr/bin/env bash
# Downloads the three public sources used in the paper into ./data
set -euo pipefail
HF=https://huggingface.co/datasets
mkdir -p data/cic data/unsw
for d in monday tuesday wednesday thursday friday; do
  [ -f data/cic/$d.csv ] || wget -q -O data/cic/$d.csv $HF/bvk/CICIDS-2017/resolve/main/$d.csv
done
if [ ! -d data/orig ]; then
  wget -q -O data/glf.zip $HF/bencorn/CICIDS2017/resolve/main/csvs/GeneratedLabelledFlows.zip
  unzip -q -o data/glf.zip -d data/orig
fi
[ -f data/unsw/raw_data.parquet ] || wget -q -O data/unsw/raw_data.parquet $HF/research-simulation26/unsw-nb15-parquet/resolve/main/raw_data.parquet
echo "data ready"
