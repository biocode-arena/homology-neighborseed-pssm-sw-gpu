#!/bin/bash
# Builds the CUDA search binary into search/bin/ (run from anywhere).
set -e
cd "$(dirname "$0")"
mkdir -p bin
nvcc -O3 -std=c++17 -Wno-deprecated-gpu-targets -Xcompiler -fopenmp -Xcompiler -O3 -o bin/nsearch.tmp search.cu -lgomp
mv -f bin/nsearch.tmp bin/nsearch
