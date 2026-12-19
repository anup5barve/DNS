#!/bin/sh
# Packs the source tree for upload to Colab (dns_colab.ipynb, SOURCE = "upload"
# or "drive"): no builds, outputs, VTK files or git metadata.
#   sh colab/pack_source.sh [out.tar.gz]     default: output/colab/dns_src.tar.gz
set -e
root=$(cd "$(dirname "$0")/.." && pwd)
out=${1:-$root/output/colab/dns_src.tar.gz}
mkdir -p "$(dirname "$out")"
# COPYFILE_DISABLE: no macOS ._* resource files in the archive.
COPYFILE_DISABLE=1 tar -czf "$out" -C "$(dirname "$root")" \
  --exclude='build*' --exclude='output' --exclude='.git' --exclude='__pycache__' \
  --exclude='.ipynb_checkpoints' --exclude='*.vtr' --exclude='*.pvd' --exclude='.DS_Store' \
  "$(basename "$root")"
echo "$out ($(du -h "$out" | cut -f1))"
