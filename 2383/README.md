# 2383-bus GAT-TCN-TimeMixer unit-commitment prediction

This folder contains the 2383-bus GAT-TCN-TimeMixer project: input and processed data, Gurobi-generated unit-commitment and dispatch labels, model source, parameters, post-processing and run scripts. Experiment outputs and trained checkpoints are omitted. Each daily sample has 72 twenty-minute intervals. The chronological split is 255 training days, 55 validation days and 55 test days.

## Included contents

- `data/raw/`: bus, branch, generator, renewable mapping, carbon assumptions and PTDF inputs.
- `data/processed/`: 365-day load and renewable scenarios and dataset manifest.
- `outputs/gurobi/`: Gurobi supervised labels, daily solver summaries, sample solve times and run metadata.
- `src/`: GAT-TCN-TimeMixer network, dataset loader, training, evaluation, Gurobi interface and two-stage post-processing.
- `configs/`: the default model/training configuration and carbon-price assumptions used by the default run.
- `run_gurobi.py`, `run_train.py`: interfaces to generate labels and train/evaluate the model.

## Environment

The project was developed with Python 3.11, PyTorch and Gurobi 13.0. The recorded workstation used CUDA 12.8. Install dependencies in a Python environment with a compatible CUDA-enabled PyTorch build and an available Gurobi license.

```powershell
python -m pip install -r requirements.txt
```

## Run the model

Run commands from this directory. Existing Gurobi labels are included. Training creates a checkpoint and evaluation outputs under `runs/`.

```powershell
python run_train.py --config configs/default.yaml --device auto
```

To regenerate the solver labels for all days (requires Gurobi):

```powershell
python run_gurobi.py
```

After training, use the evaluation interface to evaluate the generated checkpoint. Test outputs are written under `runs/`.

## Post-processing

The test pipeline thresholds commitment probabilities, enforces generator and renewable bounds, repairs daily commitment and dispatch feasibility, and then screens and repairs line flows with PTDF. The first repair stage does not include PTDF constraints; the second stage uses PTDF screening and local repair. The implementation is in `src/postprocess.py` and is called by the evaluation interface in `src/train.py`.

## Data provenance

See [`DATA_SOURCES.md`](DATA_SOURCES.md) for data sources and preparation notes. Gurobi labels and solver timing summaries are retained. Model checkpoints, prediction metrics and other model run outputs are intentionally excluded. Regenerating labels requires a valid Gurobi license.
