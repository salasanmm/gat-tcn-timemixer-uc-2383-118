"""PTDF-constrained spatial UC/ED label generator for the 2383-bus case."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.carbon import load_carbon_config


def _spatial_mappings(project_dir: Path, bus: pd.DataFrame):
    """Allocate totals to buses without changing any system total."""
    n = len(bus)
    load_weight = np.maximum(bus["Pd"].to_numpy(dtype=float), 0.0)
    if load_weight.sum() <= 0:
        load_weight[:] = 1.0
    load_weight /= load_weight.sum()
    stride = max(1, n // 48)
    wind_sites = np.arange(0, n, stride, dtype=int)[:48]
    # Twelve co-located wind/PV buses plus distinct PV sites create the mixed
    # bus categories required by the spatial scenario.
    solar_candidates = np.arange(17, n, stride, dtype=int)
    solar_sites = np.unique(np.concatenate([wind_sites[:12], solar_candidates]))[:48]
    wind_weight = np.zeros(n, dtype=float); solar_weight = np.zeros(n, dtype=float)
    wind_weight[wind_sites] = 1.0 / len(wind_sites)
    solar_weight[solar_sites] = 1.0 / len(solar_sites)
    mapping = pd.DataFrame({"bus_i": bus.bus_i.astype(int), "load_weight": load_weight,
                            "wind_weight": wind_weight, "solar_weight": solar_weight})
    mapping.to_csv(project_dir / "data" / "raw" / "bus_spatial_mapping.csv", index=False, encoding="utf-8-sig")
    return load_weight, wind_weight, solar_weight


def _startup_shutdown_costs(project_dir: Path, gen: pd.DataFrame):
    startup = 100.0 * gen.pmax.to_numpy(dtype=float)
    shutdown = 20.0 * gen.pmax.to_numpy(dtype=float)
    pd.DataFrame({"generator_id": gen.id.astype(int), "startup_cost_cny": startup,
                  "shutdown_cost_cny": shutdown,
                  "assumption": "100/20 CNY per MW-pmax event"}).to_csv(
        project_dir / "data" / "raw" / "generator_startup_shutdown_costs.csv",
        index=False, encoding="utf-8-sig")
    return startup, shutdown


def _load_full_ptdf(raw_dir: Path, bus: pd.DataFrame, branch: pd.DataFrame) -> np.ndarray:
    """Load supplied PTDF, or recompute all branch rows when its row count differs."""
    supplied = pd.read_csv(raw_dir / "ptdf.csv", header=None).to_numpy(dtype=float)
    if supplied.shape == (len(branch), len(bus)):
        return supplied
    # Recompute a full DC PTDF from the branch topology. Bus 1 is the reference.
    from scipy.sparse import lil_matrix
    from scipy.sparse.linalg import factorized
    n = len(bus); slack = 0; non_slack = np.arange(1, n)
    bbus = lil_matrix((n, n), dtype=float)
    for row in branch.itertuples(index=False):
        i, j = int(row.fbus) - 1, int(row.tbus) - 1
        x = float(row.x)
        susceptance = 1.0 / x if abs(x) > 1e-9 else 1e6
        bbus[i, i] += susceptance; bbus[j, j] += susceptance
        bbus[i, j] -= susceptance; bbus[j, i] -= susceptance
    solve = factorized(bbus.tocsc()[1:, 1:])
    theta = np.zeros((n - 1, n), dtype=float)
    theta[:, 1:] = solve(np.eye(n - 1))
    full = np.empty((len(branch), n), dtype=float)
    for k, row in enumerate(branch.itertuples(index=False)):
        i, j = int(row.fbus) - 1, int(row.tbus) - 1
        full[k] = ((theta[i - 1] if i else 0.0) - (theta[j - 1] if j else 0.0)) / max(abs(float(row.x)), 1e-9)
    return full


def _add_carbon_cost(model: Any, emission_by_slot: list, load_mwh: float,
                     config: dict, name: str):
    """Add daily convex block carbon cost; return the linear objective term."""
    import gurobipy as gp
    from gurobipy import GRB

    allowance = float(config["free_allocation_tco2_per_mwh_load"]) * load_mwh
    excess = model.addVar(lb=0.0, name=f"{name}_excess_t")
    model.addConstr(excess >= gp.quicksum(emission_by_slot) - allowance,
                    name=f"{name}_above_free_allocation")
    blocks, costs = [], []
    for k, band in enumerate(config["carbon_price_bands"]):
        rate = band["width_tco2_per_mwh_load"]
        width = GRB.INFINITY if rate is None else float(rate) * load_mwh
        q = model.addVar(lb=0.0, ub=width, name=f"{name}_tier_{k + 1}_tco2")
        blocks.append(q)
        costs.append(q * float(band["price_cny_per_tco2"]))
    model.addConstr(gp.quicksum(blocks) >= excess,
                    name=f"{name}_allocate_excess_to_tiers")
    return gp.quicksum(costs)


def _solve_one_day(day: int, load: np.ndarray, wind: np.ndarray, solar: np.ndarray,
                   gen: pd.DataFrame, price: pd.DataFrame, carbon: dict,
                   prev_u: np.ndarray, prev_p: np.ndarray, remain_up: np.ndarray,
                   remain_down: np.ndarray, time_limit: float, mip_gap: float,
                   output_flag: int, ptdf: np.ndarray, line_limits: np.ndarray,
                   gen_bus: np.ndarray, load_weight: np.ndarray,
                   wind_weight: np.ndarray, solar_weight: np.ndarray,
                   startup_cost: np.ndarray, shutdown_cost: np.ndarray):
    import gurobipy as gp
    from gurobipy import GRB

    dt = float(carbon["time_step_hours"])
    T, G = len(load), len(gen)
    pmin = gen.pmin.to_numpy(dtype=float)
    pmax = gen.pmax.to_numpy(dtype=float)
    rup = np.maximum(0.0, gen.rup.to_numpy(dtype=float) * dt)
    rdown = np.maximum(0.0, gen.rdown.to_numpy(dtype=float) * dt)
    # Dataset fields tgon/tgoff are interpreted as minimum up/down hours.
    min_up = np.maximum(1, np.ceil(gen.tgon.to_numpy(dtype=float) / dt - 1e-9).astype(int))
    min_down = np.maximum(1, np.ceil(gen.tgoff.to_numpy(dtype=float) / dt - 1e-9).astype(int))
    ef = float(carbon["emission_factor_tco2_per_mwh_e"])
    marginal_cost = price.b.to_numpy(dtype=float)

    model = gp.Model(f"case2383_uc_day_{day:03d}")
    model.Params.OutputFlag = int(output_flag)
    model.Params.MIPGap = float(mip_gap)
    if time_limit > 0:
        model.Params.TimeLimit = float(time_limit)
    # Keep a fixed seed, while allowing the available CPU threads to accelerate
    # the large PTDF-constrained MIP. These settings do not remove constraints.
    model.Params.Seed = 42
    model.Params.Threads = 0
    model.Params.MIPFocus = 1
    model.Params.Heuristics = 0.2

    u = model.addVars(G, T, vtype=GRB.BINARY, name="u")
    start = model.addVars(G, T, vtype=GRB.BINARY, name="start")
    stop = model.addVars(G, T, vtype=GRB.BINARY, name="stop")
    p = model.addVars(G, T, lb=0.0, name="p_mw")
    wind_use = model.addVars(T, lb=0.0, name="wind_used_mw")
    solar_use = model.addVars(T, lb=0.0, name="solar_used_mw")
    # Precompute PTDF coefficients for variable injections. This is algebraically
    # identical to bus-wise net-injection construction but avoids expanding 2383
    # terms for every line and time point.
    line_gen = ptdf[:, gen_bus]
    line_wind = ptdf @ wind_weight
    line_solar = ptdf @ solar_weight
    line_load = ptdf @ load_weight

    for g in range(G):
        if pmax[g] <= 0:
            for t in range(T):
                model.addConstr(u[g, t] == 0)
                model.addConstr(start[g, t] == 0)
                model.addConstr(stop[g, t] == 0)
                model.addConstr(p[g, t] == 0)
            continue
        for t in range(T):
            model.addConstr(p[g, t] >= pmin[g] * u[g, t], name=f"pmin_{g}_{t}")
            model.addConstr(p[g, t] <= pmax[g] * u[g, t], name=f"pmax_{g}_{t}")
            prev_status = int(prev_u[g]) if t == 0 else u[g, t - 1]
            model.addConstr(u[g, t] - prev_status == start[g, t] - stop[g, t],
                            name=f"commitment_transition_{g}_{t}")
            model.addConstr(start[g, t] + stop[g, t] <= 1,
                            name=f"exclusive_transition_{g}_{t}")
            prev_power = float(prev_p[g]) if t == 0 else p[g, t - 1]
            prev_on = int(prev_u[g]) if t == 0 else u[g, t - 1]
            # Startup/shutdown ramp data are absent; pmax is the standard big-M
            # relaxation for transitions, while rup/rdown apply during operation.
            model.addConstr(p[g, t] - prev_power <= rup[g] * prev_on + pmax[g] * start[g, t],
                            name=f"ramp_up_{g}_{t}")
            model.addConstr(prev_power - p[g, t] <= rdown[g] * u[g, t] + pmax[g] * stop[g, t],
                            name=f"ramp_down_{g}_{t}")

            # Carry obligations from the previous day across the day boundary.
            if t < int(remain_up[g]):
                model.addConstr(u[g, t] == 1, name=f"carry_min_up_{g}_{t}")
            if t < int(remain_down[g]):
                model.addConstr(u[g, t] == 0, name=f"carry_min_down_{g}_{t}")

            # Rolling minimum up/down constraints; obligations extending beyond
            # today's horizon are carried into the next day's initial state.
            up_start = max(0, t - min_up[g] + 1)
            down_start = max(0, t - min_down[g] + 1)
            up_starts = gp.quicksum(start[g, k] for k in range(up_start, t + 1))
            down_stops = gp.quicksum(stop[g, k] for k in range(down_start, t + 1))
            model.addConstr(up_starts <= u[g, t],
                            name=f"min_up_{g}_{t}")
            model.addConstr(down_stops <= 1 - u[g, t],
                            name=f"min_down_{g}_{t}")

    for t in range(T):
        model.addConstr(wind_use[t] <= float(wind[t]), name=f"wind_available_{t}")
        model.addConstr(solar_use[t] <= float(solar[t]), name=f"solar_available_{t}")
        model.addConstr(gp.quicksum(p[g, t] for g in range(G)) + wind_use[t] + solar_use[t]
                         == float(load[t]), name=f"system_power_balance_{t}")

        # Spatial DC flow: PTDF is fixed, while bus net injections vary each slot.
        for line in range(ptdf.shape[0]):
            expr = gp.quicksum(float(line_gen[line, g]) * p[g, t] for g in range(G))
            expr += float(line_wind[line]) * wind_use[t]
            expr += float(line_solar[line]) * solar_use[t]
            expr -= float(line_load[line]) * float(load[t])
            model.addConstr(expr <= float(line_limits[line]), name=f"ptdf_pos_{line}_{t}")
            model.addConstr(expr >= -float(line_limits[line]), name=f"ptdf_neg_{line}_{t}")

    emissions = [gp.quicksum(p[g, t] * ef * dt for g in range(G)) for t in range(T)]
    daily_load_mwh = float(np.sum(load) * dt)
    carbon_cost = _add_carbon_cost(model, emissions, daily_load_mwh, carbon, f"carbon_day_{day}")
    # Existing price.csv fields a/c/d_carbon are all zero in this case. Use b as
    # the supplied linear marginal generation cost. A tiny curtailment tie-break
    # only resolves otherwise equal-cost solutions in favor of renewable use.
    energy_cost = gp.quicksum(p[g, t] * marginal_cost[g] * dt for g in range(G) for t in range(T))
    renewable_tiebreak = 1e-4 * gp.quicksum(
        (float(wind[t]) - wind_use[t]) + (float(solar[t]) - solar_use[t]) for t in range(T)
    )
    transition_cost = gp.quicksum(startup_cost[g] * start[g, t] + shutdown_cost[g] * stop[g, t]
                                  for g in range(G) for t in range(T))
    model.setObjective(energy_cost + transition_cost + carbon_cost + renewable_tiebreak, GRB.MINIMIZE)
    model.optimize()

    if model.SolCount == 0:
        raise RuntimeError(f"Gurobi found no feasible incumbent for day {day}; status={model.Status}")
    u_day = np.asarray([[round(u[g, t].X) for t in range(T)] for g in range(G)], dtype=np.int8)
    p_day = np.asarray([[p[g, t].X for t in range(T)] for g in range(G)], dtype=np.float32)
    wu = np.asarray([wind_use[t].X for t in range(T)], dtype=np.float32)
    su = np.asarray([solar_use[t].X for t in range(T)], dtype=np.float32)
    emission_day = np.asarray([emissions[t].getValue() for t in range(T)], dtype=np.float32)

    # Track each unit's consecutive on/off duration for boundary min-up/down constraints.
    next_up = np.zeros(G, dtype=np.int32)
    next_down = np.zeros(G, dtype=np.int32)
    for g in range(G):
        state = int(u_day[g, -1])
        elapsed = 1
        for t in range(T - 2, -1, -1):
            if int(u_day[g, t]) != state:
                break
            elapsed += 1
        if state:
            next_up[g] = max(0, int(min_up[g]) - elapsed)
        else:
            next_down[g] = max(0, int(min_down[g]) - elapsed)
    record = {
        "status": u_day, "power_mw": p_day, "wind_used_mw": wu,
        "solar_used_mw": su, "emissions_tco2": emission_day,
        "wind_available_mw": wind.astype(np.float32),
        "solar_available_mw": solar.astype(np.float32),
        "load_total_mw": load.astype(np.float32),
        "objective_cny": float(model.ObjVal), "energy_cost_cny": float(energy_cost.getValue()),
        "carbon_cost_cny": float(carbon_cost.getValue()),
        "startup_cost_cny": float(gp.quicksum(startup_cost[g] * start[g, t] for g in range(G) for t in range(T)).getValue()),
        "shutdown_cost_cny": float(gp.quicksum(shutdown_cost[g] * stop[g, t] for g in range(G) for t in range(T)).getValue()),
        "mip_gap": float(model.MIPGap) if model.IsMIP else 0.0,
        "solve_time_s": float(model.Runtime), "status_code": int(model.Status),
        "next_u": u_day[:, -1].copy(), "next_p": p_day[:, -1].copy(),
        "next_remain_up": next_up, "next_remain_down": next_down,
    }
    return record


def run_solver(project_dir: Path, output_dir: Path, day_start: int = 0,
               day_end: int = 364, time_limit: float = 0.0,
               mip_gap: float = 0.01, output_flag: int = 0) -> None:
    """Solve selected days in order, writing a wide CSV and training NPZ."""
    import gurobipy  # noqa: F401 -- fail early with an actionable import message

    raw_dir = project_dir / "data" / "raw"
    scenario_path = project_dir / "data" / "processed" / "scenario_20min.csv"
    scenario = pd.read_csv(scenario_path).sort_values(["day_index_0based", "slot_index_0based"])
    gen = pd.read_csv(raw_dir / "gen.csv")
    price = pd.read_csv(raw_dir / "price.csv")
    bus = pd.read_csv(raw_dir / "bus.csv")
    branch = pd.read_csv(raw_dir / "branch.csv")
    ptdf = _load_full_ptdf(raw_dir, bus, branch)
    if ptdf.shape != (len(branch), len(bus)):
        raise ValueError(f"Full PTDF shape {ptdf.shape} does not match branch/bus {(len(branch), len(bus))}")
    line_limits = branch.limit.to_numpy(dtype=float)
    bus_ids = {int(v): i for i, v in enumerate(bus.bus_i)}
    gen_bus = np.asarray([bus_ids[int(v)] for v in gen.bus], dtype=np.int64)
    load_weight, wind_weight, solar_weight = _spatial_mappings(project_dir, bus)
    startup_cost, shutdown_cost = _startup_shutdown_costs(project_dir, gen)
    if len(gen) != 327 or len(price) != len(gen):
        raise ValueError("Expected 327 generator rows and one price row per generator")
    if not np.allclose(price[["a", "c", "d_carbon"]].to_numpy(dtype=float), 0.0):
        raise ValueError("This solver assumes supplied a/c/d_carbon fields are zero; inspect price.csv first")
    # Gurobi is imported by this function only, so users can prepare data or train
    # other components without it; this call also confirms the installed license.
    import gurobipy as gp
    try:
        probe = gp.Model("gurobi_license_check")
        probe.Params.OutputFlag = 0
        probe.dispose()
    except Exception as exc:
        raise RuntimeError("Gurobi Python package was found, but its license could not create a model") from exc
    carbon = load_carbon_config(project_dir / "configs" / "carbon_baseline.yaml")
    days = sorted(int(x) for x in scenario.day_index_0based.unique())
    if day_start < 0 or day_end >= len(days) or day_start > day_end:
        raise ValueError(f"Invalid day range {day_start}..{day_end}; data has {len(days)} days")

    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "dispatch_results.csv"
    labels_path = output_dir / "solver_labels.npz"
    selected_days = days[day_start:day_end + 1]
    n_days, n_gen, n_slots = len(selected_days), len(gen), 72
    all_u = np.zeros((n_days, n_gen, n_slots), dtype=np.int8)
    all_p = np.zeros((n_days, n_gen, n_slots), dtype=np.float32)
    all_wu = np.zeros((n_days, n_slots), dtype=np.float32)
    all_su = np.zeros_like(all_wu)
    all_wa = np.zeros_like(all_wu)
    all_sa = np.zeros_like(all_wu)
    all_load = np.zeros_like(all_wu)
    all_emissions = np.zeros_like(all_wu)
    summaries = []

    # Wide CSV: one row per date/20-minute period, with one u/P column per unit.
    metadata_cols = ["day_index_0based", "slot_index_0based", "interval_start",
                     "load_total_mw", "wind_available_mw", "wind_used_mw", "wind_curtailed_mw",
                     "solar_available_mw", "solar_used_mw", "solar_curtailed_mw",
                     "emissions_tco2_interval", "daily_carbon_cost_cny", "daily_objective_cny"]
    unit_cols = [name for i in range(n_gen) for name in (f"u_{i+1:03d}", f"p_{i+1:03d}_mw")]
    with csv_path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=metadata_cols + unit_cols)
        writer.writeheader()
        for offset, day in enumerate(selected_days):
            one = scenario[scenario.day_index_0based == day].sort_values("slot_index_0based")
            if len(one) != n_slots:
                raise ValueError(f"Day {day} has {len(one)} slots; expected {n_slots}")
            load = one.load_total_mw.to_numpy(dtype=float)
            wind = one.wind_available_mw.to_numpy(dtype=float)
            solar = one.solar_available_mw.to_numpy(dtype=float)
            # The learning sample is one complete day with no previous-day
            # state features. Therefore every day uses the same declared initial
            # condition instead of inheriting hidden solver state from another day.
            prev_u = np.zeros(n_gen, dtype=np.int8)
            prev_p = np.zeros(n_gen, dtype=np.float64)
            remain_up = np.zeros(n_gen, dtype=np.int32)
            remain_down = np.zeros(n_gen, dtype=np.int32)
            result = _solve_one_day(day, load, wind, solar, gen, price, carbon,
                                    prev_u, prev_p, remain_up, remain_down,
                                    time_limit, mip_gap, output_flag, ptdf, line_limits,
                                    gen_bus, load_weight, wind_weight, solar_weight,
                                    startup_cost, shutdown_cost)
            result.pop("next_u")
            result.pop("next_p")
            result.pop("next_remain_up")
            result.pop("next_remain_down")
            all_u[offset] = result["status"]
            all_p[offset] = result["power_mw"]
            all_wu[offset] = result["wind_used_mw"]
            all_su[offset] = result["solar_used_mw"]
            all_wa[offset] = result["wind_available_mw"]
            all_sa[offset] = result["solar_available_mw"]
            all_load[offset] = result["load_total_mw"]
            all_emissions[offset] = result["emissions_tco2"]
            summaries.append({"day_index_0based": day, "objective_cny": result["objective_cny"],
                              "energy_cost_cny": result["energy_cost_cny"],
                              "startup_cost_cny": result["startup_cost_cny"],
                              "shutdown_cost_cny": result["shutdown_cost_cny"],
                              "carbon_cost_cny": result["carbon_cost_cny"],
                              "daily_emissions_tco2": float(result["emissions_tco2"].sum()),
                              "daily_load_mwh": float(result["load_total_mw"].sum() * carbon["time_step_hours"]),
                              "wind_used_mwh": float(result["wind_used_mw"].sum() * carbon["time_step_hours"]),
                              "solar_used_mwh": float(result["solar_used_mw"].sum() * carbon["time_step_hours"]),
                              "mip_gap": result["mip_gap"], "solve_time_s": result["solve_time_s"],
                              "gurobi_status_code": result["status_code"]})
            for t in range(n_slots):
                row = {
                    "day_index_0based": day, "slot_index_0based": t,
                    "interval_start": f"{t // 3:02d}:{(t % 3) * 20:02d}",
                    "load_total_mw": float(load[t]), "wind_available_mw": float(wind[t]),
                    "wind_used_mw": float(result["wind_used_mw"][t]),
                    "wind_curtailed_mw": float(wind[t] - result["wind_used_mw"][t]),
                    "solar_available_mw": float(solar[t]), "solar_used_mw": float(result["solar_used_mw"][t]),
                    "solar_curtailed_mw": float(solar[t] - result["solar_used_mw"][t]),
                    "emissions_tco2_interval": float(result["emissions_tco2"][t]),
                    "daily_carbon_cost_cny": result["carbon_cost_cny"],
                    "daily_objective_cny": result["objective_cny"],
                }
                for g in range(n_gen):
                    row[f"u_{g+1:03d}"] = int(result["status"][g, t])
                    row[f"p_{g+1:03d}_mw"] = float(result["power_mw"][g, t])
                writer.writerow(row)
            print(
                f"Solved day {day + 1}/{len(days)} | "
                f"total_cost={result['objective_cny']:.2f} CNY | "
                f"energy={result['energy_cost_cny']:.2f} | "
                f"startup={result['startup_cost_cny']:.2f} | "
                f"shutdown={result['shutdown_cost_cny']:.2f} | "
                f"carbon_cost={result['carbon_cost_cny']:.2f} | "
                f"emissions={result['emissions_tco2'].sum():.2f} tCO2 | "
                f"wind_used={result['wind_used_mw'].sum() * carbon['time_step_hours']:.2f} MWh | "
                f"solar_used={result['solar_used_mw'].sum() * carbon['time_step_hours']:.2f} MWh | "
                f"solve_time={result['solve_time_s']:.2f}s",
                flush=True,
            )

    np.savez_compressed(labels_path, status=all_u, power_mw=all_p,
                         wind_used_mw=all_wu, solar_used_mw=all_su,
                         wind_available_mw=all_wa, solar_available_mw=all_sa,
                         load_total_mw=all_load, emissions_tco2=all_emissions,
                         day_indices=np.asarray(selected_days, dtype=np.int32))
    summary_path = output_dir / "daily_solver_summary.csv"
    summary_frame = pd.DataFrame(summaries)
    summary_frame.to_csv(summary_path, index=False, encoding="utf-8-sig")
    # Keep the three supervised targets in separate, stable files.
    dispatch = pd.read_csv(csv_path, encoding="utf-8-sig")
    u_cols = [c for c in dispatch.columns if c.startswith("u_")]
    p_cols = [c for c in dispatch.columns if c.startswith("p_")]
    dispatch[["day_index_0based", "slot_index_0based", "interval_start"] + u_cols].to_csv(
        output_dir / "generator_commitment.csv", index=False, encoding="utf-8-sig")
    dispatch[["day_index_0based", "slot_index_0based", "interval_start"] + p_cols].to_csv(
        output_dir / "generator_power.csv", index=False, encoding="utf-8-sig")
    dispatch[["day_index_0based", "slot_index_0based", "interval_start",
              "load_total_mw", "wind_available_mw", "wind_used_mw", "wind_curtailed_mw",
              "solar_available_mw", "solar_used_mw", "solar_curtailed_mw",
              "emissions_tco2_interval", "daily_carbon_cost_cny", "daily_objective_cny"]].to_csv(
        output_dir / "renewable_dispatch.csv", index=False, encoding="utf-8-sig")
    summary_frame[["day_index_0based", "solve_time_s"]].rename(
        columns={"solve_time_s": "gurobi_solve_time_s"}).to_csv(
            output_dir / "sample_solve_times.csv", index=False, encoding="utf-8-sig")
    metadata = {
        "model_scope": "2383-bus spatial UC/ED with supplied PTDF sensitivities",
        "ptdf_monitored_lines": int(ptdf.shape[0]),
        "branch_rows": int(len(branch)),
        "spatial_mapping": "positive Pd load weights plus deterministic 48 wind/48 solar equal-share sites",
        "days_solved": selected_days,
        "time_step_minutes": 20,
        "min_up_down_interpretation": "tgon/tgoff are hours, converted to 20-minute periods",
        "ramp_interpretation": "rup/rdown are MW per hour, multiplied by 1/3 hour",
        "initial_condition": "each day is solved independently; all generators start off with zero prior output and no carried min-up/down obligation",
        "startup_shutdown_cost": "100/20 CNY per MW-pmax startup/shutdown event",
        "generation_cost": "price.csv column b interpreted as CNY/MWh marginal cost",
        "objective_tiebreak": "renewable curtailment penalty 1e-4 CNY/MWh-equivalent, only for equal-cost tie breaking",
        "carbon_config": "configs/carbon_baseline.yaml",
        "csv": csv_path.name,
        "training_labels": labels_path.name,
    }
    (output_dir / "solver_run_metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote dispatch CSV: {csv_path}")
    print(f"Wrote training labels: {labels_path}")
    print(f"Wrote daily summary: {summary_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run standalone Gurobi UC/ED to generate training labels")
    parser.add_argument("--project-dir", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/gurobi"))
    parser.add_argument("--day-start", type=int, default=0, help="0-based first day; default solves full year")
    parser.add_argument("--day-end", type=int, default=364, help="0-based final day, inclusive")
    parser.add_argument("--time-limit", type=float, default=0.0, help="seconds per day; 0 means no limit")
    parser.add_argument("--mip-gap", type=float, default=0.01)
    parser.add_argument("--output-flag", type=int, choices=[0, 1], default=0)
    args = parser.parse_args()
    output = args.output_dir if args.output_dir.is_absolute() else args.project_dir / args.output_dir
    run_solver(args.project_dir.resolve(), output.resolve(), args.day_start, args.day_end,
               args.time_limit, args.mip_gap, args.output_flag)


if __name__ == "__main__":
    main()
