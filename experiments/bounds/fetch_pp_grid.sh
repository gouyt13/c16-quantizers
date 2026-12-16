#!/bin/sh
# Download the Pages-Printems Gaussian quantization grids and extract the 16-point grids
# in four and two dimensions (16_4_nopti, 16_2_nopti) into data/ (not tracked).
# Checksums are those of the copies used for the paper.
set -eu
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
mkdir -p "$ROOT/data/pages_printems"
cd "$ROOT/data/pages_printems"
curl -fsSL -o mult_dimensional_grids.zip \
  http://www.quantize.maths-fi.com/sites/default/files/quantization_grids/mult_dimensional_grids.zip
echo "cc30cfc248e103ac9e43ed4ead91eda999a2956f1dc740f32b72c76485d7284a  mult_dimensional_grids.zip" | sha256sum -c -
unzip -o -q mult_dimensional_grids.zip 16_4_nopti 16_2_nopti
echo "0eb97461dbb178337b988bfd13a6bcea6f3ccf73dc1211541d01ce520d926a22  16_4_nopti" | sha256sum -c -
echo "28c947876cc6b9166259796c3d7ff27143802ef4ed64d0093904192a91c43cf2  16_2_nopti" | sha256sum -c -
