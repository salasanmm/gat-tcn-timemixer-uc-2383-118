from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class ScenarioDataset(Dataset):
    """One item is one day: 72 known scenario points and optional solver labels."""

    def __init__(self, processed_dir: str | Path, label_dir: str | Path | None = None,
                 day_start: int = 0, day_end: int = 364, fit_stats: Optional[dict] = None,
                 label_path: str | Path | None = None,
                 include_injection_weights: bool = False):
        self.processed_dir = Path(processed_dir)
        self.label_dir = Path(label_dir) if label_dir else None
        self.label_path = Path(label_path) if label_path else None
        scenario = pd.read_csv(self.processed_dir / "scenario_20min.csv")
        scenario = scenario.sort_values(["day_index_0based", "slot_index_0based"])
        days = sorted(scenario.day_index_0based.unique())
        self.days = [int(d) for d in days if day_start <= d <= day_end]
        table = scenario.set_index(["day_index_0based", "slot_index_0based"])
        # The compact dynamic input is system-level because the supplied renewable file
        # contains system totals, not plant-to-bus allocations.
        cols = ["load_total_mw", "wind_available_mw", "solar_available_mw"]
        self.x_raw = np.stack([
            table[c].unstack("slot_index_0based").loc[self.days].to_numpy(float) for c in cols
        ], axis=-1)
        self.x = self.x_raw.copy()
        self.stats = fit_stats or self._fit_stats(self.x)
        self.x = self._normalize(self.x, self.stats)
        self.bus = pd.read_csv(self.processed_dir.parent / "raw" / "bus.csv")
        self.gen = pd.read_csv(self.processed_dir.parent / "raw" / "gen.csv")

        # Static features kept small and numeric. The GAT still receives topology.
        bus_cols = ["Pd", "Qd", "baseKV", "zone", "Vmax", "Vmin"]
        self.bus_static = self.bus[bus_cols].fillna(0).to_numpy(np.float32)
        self.bus_static = (self.bus_static - self.bus_static.mean(0, keepdims=True)) / (self.bus_static.std(0, keepdims=True) + 1e-6)
        if include_injection_weights:
            mapping_path = self.processed_dir.parent / "raw" / "bus_spatial_mapping.csv"
            mapping = pd.read_csv(mapping_path).set_index("bus_i").reindex(self.bus.bus_i)
            weight_cols = ["load_weight", "wind_weight", "solar_weight"]
            weights = mapping[weight_cols].fillna(0).to_numpy(np.float32)
            if np.any(weights < 0) or not np.allclose(weights.sum(0), 1.0, atol=1e-5):
                raise ValueError(f"Invalid bus injection weights in {mapping_path}")
            self.bus_static = np.concatenate(
                [self.bus_static, weights * len(self.bus)], axis=1).astype(np.float32)
        gen_cols = ["pmin", "pmax", "rup", "rdown", "tgoff", "tgon"]
        self.gen_static = self.gen[gen_cols].fillna(0).to_numpy(np.float32)
        self.gen_bus_index = self._make_bus_index(self.gen["bus"].to_numpy(), self.bus["bus_i"].to_numpy())
        self.labels = self._load_labels()

    @staticmethod
    def _fit_stats(x):
        return {"mean": x.reshape(-1, x.shape[-1]).mean(0).astype(np.float32),
                "std": (x.reshape(-1, x.shape[-1]).std(0) + 1e-6).astype(np.float32)}

    @staticmethod
    def _normalize(x, stats):
        return (x - stats["mean"]) / stats["std"]

    @staticmethod
    def _make_bus_index(gen_bus, bus_ids):
        mapping = {int(v): i for i, v in enumerate(bus_ids)}
        try:
            return np.asarray([mapping[int(v)] for v in gen_bus], dtype=np.int64)
        except KeyError as exc:
            raise ValueError(f"Generator bus is absent from bus.csv: {exc}") from exc

    def _load_labels(self):
        if self.label_dir is None and self.label_path is None:
            return None
        path = self.label_path or (self.label_dir / "solver_labels.npz")
        if not path.exists():
            return None
        data = np.load(path)
        # The standalone solver may write a selected day range. Align labels by
        # explicit day_indices instead of assuming its first axis is day 0..364.
        if "day_indices" in data.files:
            available_days = data["day_indices"].astype(int).tolist()
            lookup = {day: i for i, day in enumerate(available_days)}
            missing = [day for day in self.days if day not in lookup]
            if missing:
                raise ValueError(f"Solver labels do not contain requested days: {missing[:10]}")
            indices = [lookup[day] for day in self.days]
            return {key: data[key][indices] for key in data.files if key != "day_indices"}
        # Compatibility with an older full-year label file.
        return {key: data[key][self.days] for key in data.files}

    def __len__(self):
        return len(self.days)

    def __getitem__(self, idx):
        item = {
            "day": self.days[idx],
            "dynamic": torch.tensor(self.x[idx], dtype=torch.float32),
            "dynamic_raw": torch.tensor(self.x_raw[idx], dtype=torch.float32),
            "bus_static": torch.tensor(self.bus_static, dtype=torch.float32),
            "gen_static": torch.tensor(self.gen_static, dtype=torch.float32),
            "gen_bus_index": torch.tensor(self.gen_bus_index, dtype=torch.long),
        }
        if self.labels is not None:
            for key, value in self.labels.items():
                item[key] = torch.tensor(value[idx], dtype=torch.float32)
        return item
