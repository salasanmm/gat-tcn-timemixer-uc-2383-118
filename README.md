# High-renewable unit commitment: 2383-bus model and 118-bus data

This repository contains the runnable 2383-bus graph-temporal prediction project and a separate 118-bus dataset with its Gurobi-derived labels. The two systems are kept in independent folders.

## Repository layout

- `2383/`: complete model source, configuration, dataset, Gurobi labels, inference weights, post-processing and run interfaces.
- `118/`: dataset and Gurobi label files only. No model code or solver interface is included for this system.

## Large files

`2383/data/raw/ptdf.csv` is stored with Git LFS because it exceeds GitHub's regular per-file size limit. Install Git LFS before cloning or pulling this repository.

## Start with the 2383-bus project

See [`2383/README.md`](2383/README.md) for environment setup, training, evaluation-only inference and label regeneration. The precomputed solver labels and a trained checkpoint are included, so evaluation can run without resolving the full year again.

## 118-bus data

See [`118/README.md`](118/README.md) for the included input files, data split and solver-label contents.

## Reproducibility and solver license

The Gurobi labels are included as data. Regenerating them requires a working Gurobi installation and a valid license. Model training and inference use PyTorch; the exact project dependencies are listed in `2383/requirements.txt`.
