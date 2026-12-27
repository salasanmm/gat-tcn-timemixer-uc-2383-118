# 118-bus dataset and Gurobi labels

This folder contains the 118-bus system dataset and its Gurobi-derived labels. It is provided as a data package; model code, configuration and run interfaces are not included here.

## Dataset

- 365 days, 72 twenty-minute intervals per day.
- 118 buses, 186 branches and 54 conventional generators.
- 18 wind and 18 PV sites represented in the renewable-site and bus-mapping data.
- Chronological split: 255 training days, 55 validation days and 55 test days.

`data/raw/` contains network topology, generator parameters, PTDF, renewable-site mapping and cost/carbon assumptions. `data/processed/` contains the daily load and renewable input series and the dataset manifest.

## Gurobi labels

`outputs/gurobi/solver_labels.npz` contains the Gurobi schedules used as labels: generator commitment, generator power, wind utilization and PV utilization. Solver summaries and timing metadata are also included. Regenerating these labels requires Gurobi and a valid license; no solver code is included in this folder.
