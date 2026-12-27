"""Carbon accounting and piecewise carbon-cost helpers for the UC model.

The input generator file has no fuel labels. Emission factors therefore come
from an explicit, replaceable scenario assumption; they are not unit-specific
measurements. Power is MW, time is hours, emissions are tCO2, and cost is CNY.
"""
from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
import yaml


def load_carbon_config(path: str | Path = "configs/carbon_baseline.yaml") -> dict:
    with Path(path).open("r", encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def emission_factors(gen_count: int, config: Mapping) -> np.ndarray:
    """Return the fixed baseline direct-emission factor per generator."""
    factor = float(config["emission_factor_tco2_per_mwh_e"])
    if gen_count <= 0 or factor < 0:
        raise ValueError("gen_count must be positive and emission factor nonnegative")
    return np.full(gen_count, factor, dtype=np.float64)


def calculate_emissions(power_mw: np.ndarray, factors_t_per_mwh: np.ndarray,
                        time_step_hours: float = 1.0 / 3.0) -> np.ndarray:
    """Calculate emissions per time step for power shaped [..., generator, time]."""
    power = np.asarray(power_mw, dtype=np.float64)
    factors = np.asarray(factors_t_per_mwh, dtype=np.float64)
    if power.ndim < 2 or power.shape[-2] != factors.size:
        raise ValueError("power's generator axis must match the emission-factor vector")
    if np.any(power < -1e-9) or np.any(factors < 0) or time_step_hours <= 0:
        raise ValueError("power/factors must be nonnegative and time_step_hours positive")
    return np.einsum("...gt,g->...t", power, factors) * float(time_step_hours)


def tiered_carbon_cost(emissions_t: float, load_mwh: float, config: Mapping) -> float:
    """Evaluate the daily convex block tariff above a load-based free allocation."""
    if emissions_t < 0 or load_mwh < 0:
        raise ValueError("emissions and load energy must be nonnegative")
    remaining = max(0.0, emissions_t - float(config["free_allocation_tco2_per_mwh_load"]) * load_mwh)
    cost = 0.0
    for band in config["carbon_price_bands"]:
        width_rate = band["width_tco2_per_mwh_load"]
        width = float("inf") if width_rate is None else float(width_rate) * load_mwh
        charged = min(remaining, width)
        cost += charged * float(band["price_cny_per_tco2"])
        remaining -= charged
        if remaining <= 1e-12:
            break
    if remaining > 1e-8:
        raise ValueError("carbon price schedule must end with an unlimited band")
    return cost


def add_gurobi_daily_carbon_cost(model, emission_by_slot: Sequence, load_mwh: float,
                                 config: Mapping, name: str = "carbon"):
    """Add a convex daily block tariff to a Gurobi model and return its cost.

    `emission_by_slot[t]` must be a linear expression in tCO2 for interval t.
    The caller adds the returned expression to the operating-cost objective.
    This helper does not create the power variables or enforce the system model.
    """
    import gurobipy as gp
    from gurobipy import GRB

    if load_mwh < 0:
        raise ValueError("load_mwh must be nonnegative")
    total_emissions = gp.quicksum(emission_by_slot)
    allowance = float(config["free_allocation_tco2_per_mwh_load"]) * load_mwh
    excess = model.addVar(lb=0.0, name=f"{name}_excess_t")
    model.addConstr(excess >= total_emissions - allowance, name=f"{name}_above_allowance")

    cost_terms = []
    quantities = []
    for index, band in enumerate(config["carbon_price_bands"]):
        width_rate = band["width_tco2_per_mwh_load"]
        width = GRB.INFINITY if width_rate is None else float(width_rate) * load_mwh
        quantity = model.addVar(lb=0.0, ub=width, name=f"{name}_band_{index + 1}_t")
        quantities.append(quantity)
        cost_terms.append(quantity * float(band["price_cny_per_tco2"]))
    model.addConstr(gp.quicksum(quantities) >= excess, name=f"{name}_allocate_excess")
    return gp.quicksum(cost_terms)


def make_generator_factor_table(gen_csv: str | Path, output_csv: str | Path,
                                config_path: str | Path = "configs/carbon_baseline.yaml") -> None:
    """Write auditable per-unit factors for the selected baseline scenario."""
    gen = pd.read_csv(gen_csv)
    cfg = load_carbon_config(config_path)
    factors = emission_factors(len(gen), cfg)
    table = pd.DataFrame({
        "generator_id": gen["id"].astype(int),
        "emission_factor_tco2_per_mwh_e": factors,
        "factor_status": "assumed_baseline_no_fuel_label_in_source",
    })
    target = Path(output_csv)
    target.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(target, index=False)
