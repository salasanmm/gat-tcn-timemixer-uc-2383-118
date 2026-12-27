from __future__ import annotations

import time

import numpy as np


def _line_flows(power, wind, solar, load, constraints):
    return (power @ constraints["ptdf_gen"].T
            + wind[:, None] * constraints["ptdf_wind"][None, :]
            + solar[:, None] * constraints["ptdf_solar"][None, :]
            - load[:, None] * constraints["ptdf_load"][None, :])


def _solve_status(model):
    model.optimize()
    if model.SolCount == 0:
        raise RuntimeError(f"Post-processing MILP has no feasible solution (Gurobi status {model.Status}).")


def _metric_scales(constraints):
    scales = constraints.get("metric_scales", {})
    return tuple(max(float(scales.get(name, 1.0)), 1.0)
                 for name in ("power", "wind", "solar"))


def _deviation_cost(variable, scale, constraints):
    if constraints.get("dispatch_objective", "mae") == "rmse":
        return variable * variable / (scale * scale)
    return variable / scale


def _preserve_renewable(constraints, name):
    setting = constraints.get("preserve_renewable_predictions", False)
    if isinstance(setting, dict):
        return bool(setting.get(name, False))
    if isinstance(setting, (list, tuple, set)):
        return name in setting
    return bool(setting)


def _repair_commitment_sequence(pred_u, constraints, initial_u, remaining_up, remaining_down):
    """Project each unit's binary path onto its minimum up/down-time rules."""
    pred_u = np.asarray(pred_u, dtype=np.int8)
    repaired = pred_u.copy()
    for g in range(pred_u.shape[0]):
        state = int(initial_u[g])
        remaining = int(remaining_up[g] if state else remaining_down[g])
        costs = {(state, remaining): 0}
        parents = []
        for t in range(pred_u.shape[1]):
            next_costs, parent = {}, {}
            for (previous, lock), cost in costs.items():
                if lock > 0:
                    options = [(previous, lock - 1)]
                else:
                    new_state = 1 - previous
                    duration = int(constraints["min_up_steps"][g] if new_state
                                   else constraints["min_down_steps"][g])
                    options = [(previous, 0), (new_state, max(0, duration - 1))]
                for current, next_lock in options:
                    candidate_cost = cost + int(current != int(pred_u[g, t]))
                    key = (current, next_lock)
                    if candidate_cost < next_costs.get(key, float("inf")):
                        next_costs[key] = candidate_cost
                        parent[key] = (previous, lock)
            costs = next_costs
            parents.append(parent)
        state = min(costs, key=costs.get)
        for t in range(pred_u.shape[1] - 1, -1, -1):
            repaired[g, t] = state[0]
            state = parents[t][state]
    return repaired


def _ensure_generation_capacity(pred_u, load, wind, solar, pmin, pmax, constraints, initial_u):
    """Add the fewest feasible predicted-off units needed to cover net load."""
    schedule = np.asarray(pred_u, dtype=np.int8).copy()
    pmin = np.asarray(pmin, dtype=float)
    pmax = np.asarray(pmax, dtype=float)
    net_load = np.maximum(0.0, np.asarray(load) - np.asarray(wind) - np.asarray(solar))
    min_down = constraints["min_down_steps"]
    min_up = constraints["min_up_steps"]
    for t in range(schedule.shape[1]):
        while float(np.sum(pmax * schedule[:, t])) + 1e-6 < float(net_load[t]):
            eligible = []
            for g in np.flatnonzero(schedule[:, t] == 0):
                if t == 0:
                    off_duration = 0 if initial_u[g] else int(min_down[g])
                else:
                    start = t - 1
                    while start >= 0 and schedule[g, start] == 0:
                        start -= 1
                    off_duration = t - start - 1
                if off_duration >= int(min_down[g]):
                    eligible.append(int(g))
            if not eligible:
                break
            g = max(eligible, key=lambda idx: (pmax[idx] - 0.25 * pmin[idx], -pmin[idx]))
            stop = min(schedule.shape[1], t + int(min_up[g]))
            schedule[g, t:stop] = 1
            schedule = _repair_commitment_sequence(
                schedule, constraints, initial_u, np.zeros(len(initial_u), dtype=int),
                np.zeros(len(initial_u), dtype=int))
    return schedule


def _first_stage_lp_day(pred_u, pred_p, pred_w, pred_s, load, wind_available,
                        solar_available, pmin, pmax, constraints,
                        initial_u=None, initial_p=None, remaining_up=None, remaining_down=None):
    """Fast dispatch repair with thresholded commitment fixed."""
    import gurobipy as gp
    from gurobipy import GRB

    pred_u = np.asarray(pred_u, dtype=np.int8)
    pred_p = np.asarray(pred_p, dtype=float)
    pred_w, pred_s = np.asarray(pred_w, dtype=float), np.asarray(pred_s, dtype=float)
    load = np.asarray(load, dtype=float)
    wind_available = np.asarray(wind_available, dtype=float)
    solar_available = np.asarray(solar_available, dtype=float)
    g_count, slots = pred_p.shape
    initial_u = np.zeros(g_count, dtype=np.int8) if initial_u is None else np.asarray(initial_u, dtype=np.int8)
    initial_p = np.zeros(g_count, dtype=float) if initial_p is None else np.asarray(initial_p, dtype=float)
    remaining_up = np.zeros(g_count, dtype=int) if remaining_up is None else np.asarray(remaining_up, dtype=int)
    remaining_down = np.zeros(g_count, dtype=int) if remaining_down is None else np.asarray(remaining_down, dtype=int)

    for g in range(g_count):
        previous = int(initial_u[g])
        for t in range(slots):
            current = int(pred_u[g, t])
            if t < int(remaining_up[g]) and current != 1:
                return None
            if t < int(remaining_down[g]) and current != 0:
                return None
            if current > previous:
                if any(pred_u[g, k] != 1 for k in range(t, min(slots, t + int(constraints["min_up_steps"][g])))):
                    return None
            elif current < previous:
                if any(pred_u[g, k] != 0 for k in range(t, min(slots, t + int(constraints["min_down_steps"][g])))):
                    return None
            previous = current

    started = time.perf_counter()
    model = gp.Model("fixed_commitment_daily_dispatch_repair")
    model.Params.OutputFlag = 0
    p = model.addVars(g_count, slots, lb=0.0, name="p")
    w = model.addVars(slots, lb=0.0, name="wind")
    s = model.addVars(slots, lb=0.0, name="solar")
    dp = model.addVars(g_count, slots, lb=0.0, name="power_deviation")
    dw = model.addVars(slots, lb=0.0, name="wind_deviation")
    ds = model.addVars(slots, lb=0.0, name="solar_deviation")
    power_scale, wind_scale, solar_scale = _metric_scales(constraints)
    objective = gp.quicksum(_deviation_cost(dp[g, t], power_scale, constraints)
                            / (g_count * slots)
                            for g in range(g_count) for t in range(slots))
    objective += gp.quicksum(_deviation_cost(dw[t], wind_scale, constraints) / slots
                             + _deviation_cost(ds[t], solar_scale, constraints) / slots
                             for t in range(slots))
    model.setObjective(objective, GRB.MINIMIZE)

    for g in range(g_count):
        for t in range(slots):
            on = int(pred_u[g, t])
            model.addConstr(p[g, t] >= float(pmin[g]) * on)
            model.addConstr(p[g, t] <= float(pmax[g]) * on)
            model.addConstr(dp[g, t] >= p[g, t] - float(pred_p[g, t]))
            model.addConstr(dp[g, t] >= float(pred_p[g, t]) - p[g, t])
            previous_u = int(initial_u[g]) if t == 0 else int(pred_u[g, t - 1])
            previous_p = float(initial_p[g]) if t == 0 else p[g, t - 1]
            start = max(0, on - previous_u)
            stop = max(0, previous_u - on)
            model.addConstr(p[g, t] - previous_p <= float(constraints["ramp_up_mw"][g]) * previous_u
                            + float(pmax[g]) * start)
            model.addConstr(previous_p - p[g, t] <= float(constraints["ramp_down_mw"][g]) * on
                            + float(pmax[g]) * stop)

    for t in range(slots):
        model.addConstr(w[t] <= float(wind_available[t]))
        model.addConstr(s[t] <= float(solar_available[t]))
        if _preserve_renewable(constraints, "wind"):
            model.addConstr(w[t] == float(np.clip(pred_w[t], 0.0, wind_available[t])))
        if _preserve_renewable(constraints, "solar"):
            model.addConstr(s[t] == float(np.clip(pred_s[t], 0.0, solar_available[t])))
        model.addConstr(dw[t] >= w[t] - float(pred_w[t]))
        model.addConstr(dw[t] >= float(pred_w[t]) - w[t])
        model.addConstr(ds[t] >= s[t] - float(pred_s[t]))
        model.addConstr(ds[t] >= float(pred_s[t]) - s[t])
        model.addConstr(gp.quicksum(p[g, t] for g in range(g_count)) + w[t] + s[t] == float(load[t]))

    model.optimize()
    if model.SolCount == 0:
        model.dispose()
        return None
    result = (
        pred_u.copy(),
        np.asarray([[p[g, t].X for t in range(slots)] for g in range(g_count)]),
        np.asarray([w[t].X for t in range(slots)]),
        np.asarray([s[t].X for t in range(slots)]),
        time.perf_counter() - started,
    )
    model.dispose()
    return result


def first_stage_day(pred_u, pred_p, pred_w, pred_s, load, wind_available,
                    solar_available, pmin, pmax, constraints,
                    initial_u=None, initial_p=None, remaining_up=None, remaining_down=None):
    started = time.perf_counter()
    g_count = np.asarray(pred_p).shape[0]
    initial_u = np.zeros(g_count, dtype=np.int8) if initial_u is None else np.asarray(initial_u, dtype=np.int8)
    remaining_up = np.zeros(g_count, dtype=int) if remaining_up is None else np.asarray(remaining_up, dtype=int)
    remaining_down = np.zeros(g_count, dtype=int) if remaining_down is None else np.asarray(remaining_down, dtype=int)
    pred_u = _repair_commitment_sequence(pred_u, constraints, initial_u, remaining_up, remaining_down)
    pred_u = _ensure_generation_capacity(
        pred_u, load, pred_w, pred_s, pmin, pmax, constraints, initial_u)
    fast_result = _first_stage_lp_day(
        pred_u, pred_p, pred_w, pred_s, load, wind_available, solar_available,
        pmin, pmax, constraints, initial_u, initial_p, remaining_up, remaining_down)
    if fast_result is not None:
        return (*fast_result[:4], time.perf_counter() - started)
    preserve = constraints.get("preserve_renewable_predictions", False)
    if isinstance(preserve, dict):
        preserve_wind, preserve_solar = bool(preserve.get("wind")), bool(preserve.get("solar"))
    elif isinstance(preserve, (list, tuple, set)):
        preserve_wind, preserve_solar = "wind" in preserve, "solar" in preserve
    else:
        preserve_wind = preserve_solar = bool(preserve)
    preserve_options = [(preserve_wind, preserve_solar)]
    if preserve_wind:
        preserve_options.append((False, preserve_solar))
    if preserve_solar:
        preserve_options.append((False, False))
    result = None
    stage1_budget = float(constraints.get("stage1_time_limit_s", 10.0))
    for keep_wind, keep_solar in preserve_options:
        remaining_budget = stage1_budget - (time.perf_counter() - started)
        if remaining_budget <= 0.0:
            break
        stage_constraints = dict(constraints)
        stage_constraints["_stage1_remaining_time_s"] = remaining_budget
        result = _first_stage_milp_day(
            pred_u, pred_p, pred_w, pred_s, load, wind_available, solar_available,
            pmin, pmax, stage_constraints, initial_u, initial_p, remaining_up, remaining_down,
            preserve_renewable_predictions={"wind": keep_wind, "solar": keep_solar})
        if result is not None:
            break
    if result is None:
        fallback_constraints = dict(constraints)
        fallback_limit = float(constraints.get("stage1_feasibility_fallback_time_limit_s", 30.0))
        fallback_constraints["stage1_time_limit_s"] = fallback_limit
        fallback_constraints["_stage1_remaining_time_s"] = fallback_limit
        result = _first_stage_milp_day(
            pred_u, pred_p, pred_w, pred_s, load, wind_available, solar_available,
            pmin, pmax, fallback_constraints, initial_u, initial_p,
            remaining_up, remaining_down, preserve_renewable_predictions=False)
    if result is None:
        raise RuntimeError("Daily UC repair found no feasible incumbent after the bounded fallback solve.")
    return (*result[:4], time.perf_counter() - started)


def _first_stage_milp_day(pred_u, pred_p, pred_w, pred_s, load, wind_available,
                    solar_available, pmin, pmax, constraints,
                    initial_u=None, initial_p=None, remaining_up=None, remaining_down=None,
                    preserve_renewable_predictions=None):
    """Prediction-guided daily UC/ED repair without transmission constraints."""
    import gurobipy as gp
    from gurobipy import GRB

    started = time.perf_counter()
    pred_u = np.asarray(pred_u, dtype=float)
    pred_p = np.asarray(pred_p, dtype=float)
    pred_w, pred_s = np.asarray(pred_w, dtype=float), np.asarray(pred_s, dtype=float)
    load = np.asarray(load, dtype=float)
    wind_available = np.asarray(wind_available, dtype=float)
    solar_available = np.asarray(solar_available, dtype=float)
    g_count, slots = pred_p.shape
    dt = float(constraints["dt_hours"])
    min_up, min_down = constraints["min_up_steps"], constraints["min_down_steps"]
    ramp_up, ramp_down = constraints["ramp_up_mw"], constraints["ramp_down_mw"]
    initial_u = np.zeros(g_count, dtype=np.int8) if initial_u is None else np.asarray(initial_u, dtype=np.int8)
    initial_p = np.zeros(g_count, dtype=float) if initial_p is None else np.asarray(initial_p, dtype=float)
    remaining_up = np.zeros(g_count, dtype=int) if remaining_up is None else np.asarray(remaining_up, dtype=int)
    remaining_down = np.zeros(g_count, dtype=int) if remaining_down is None else np.asarray(remaining_down, dtype=int)
    preserve_renewables = (constraints.get("preserve_renewable_predictions", False)
                           if preserve_renewable_predictions is None
                           else preserve_renewable_predictions)
    if isinstance(preserve_renewables, dict):
        preserve_wind = bool(preserve_renewables.get("wind", False))
        preserve_solar = bool(preserve_renewables.get("solar", False))
    elif isinstance(preserve_renewables, (list, tuple, set)):
        preserve_wind = "wind" in preserve_renewables
        preserve_solar = "solar" in preserve_renewables
    else:
        preserve_wind = preserve_solar = bool(preserve_renewables)

    model = gp.Model("prediction_guided_daily_uc_repair")
    model.Params.OutputFlag = 0
    model.Params.MIPGap = 0.01
    model.Params.MIPFocus = 1
    model.Params.Heuristics = 0.2
    time_limit = min(float(constraints.get("_stage1_remaining_time_s", 10.0)),
                     float(constraints.get("stage1_time_limit_s", 10.0)))
    if time_limit > 0.0:
        model.Params.TimeLimit = time_limit
    u = model.addVars(g_count, slots, vtype=GRB.BINARY, name="u")
    start = model.addVars(g_count, slots, vtype=GRB.BINARY, name="start")
    stop = model.addVars(g_count, slots, vtype=GRB.BINARY, name="stop")
    p = model.addVars(g_count, slots, lb=0.0, name="p")
    w = model.addVars(slots, lb=0.0, name="wind")
    s = model.addVars(slots, lb=0.0, name="solar")
    du = model.addVars(g_count, slots, lb=0.0, name="status_deviation")
    dp = model.addVars(g_count, slots, lb=0.0, name="power_deviation")
    dw = model.addVars(slots, lb=0.0, name="wind_deviation")
    ds = model.addVars(slots, lb=0.0, name="solar_deviation")

    # One direct sum of mean absolute errors, with no tuned penalty weights.
    power_scale, wind_scale, solar_scale = _metric_scales(constraints)
    accuracy_objective = gp.quicksum(_deviation_cost(dp[g, t], power_scale, constraints)
                                     / (g_count * slots)
                                     for g in range(g_count) for t in range(slots))
    accuracy_objective += gp.quicksum(_deviation_cost(dw[t], wind_scale, constraints) / slots
                                      + _deviation_cost(ds[t], solar_scale, constraints) / slots
                                      for t in range(slots))
    accuracy_objective += gp.quicksum(du[g, t] / (g_count * slots * power_scale)
                                      for g in range(g_count) for t in range(slots))
    model.setObjective(accuracy_objective, GRB.MINIMIZE)

    for g in range(g_count):
        for t in range(slots):
            model.addConstr(p[g, t] >= float(pmin[g]) * u[g, t])
            model.addConstr(p[g, t] <= float(pmax[g]) * u[g, t])
            model.addConstr(du[g, t] >= u[g, t] - float(pred_u[g, t]))
            model.addConstr(du[g, t] >= float(pred_u[g, t]) - u[g, t])
            model.addConstr(dp[g, t] >= p[g, t] - float(pred_p[g, t]))
            model.addConstr(dp[g, t] >= float(pred_p[g, t]) - p[g, t])
            prev_u = int(initial_u[g]) if t == 0 else u[g, t - 1]
            prev_p = float(initial_p[g]) if t == 0 else p[g, t - 1]
            model.addConstr(u[g, t] - prev_u == start[g, t] - stop[g, t])
            model.addConstr(start[g, t] + stop[g, t] <= 1)
            model.addConstr(p[g, t] - prev_p <= float(ramp_up[g]) * prev_u + float(pmax[g]) * start[g, t])
            model.addConstr(prev_p - p[g, t] <= float(ramp_down[g]) * u[g, t] + float(pmax[g]) * stop[g, t])
            if t < int(remaining_up[g]):
                model.addConstr(u[g, t] == 1)
            if t < int(remaining_down[g]):
                model.addConstr(u[g, t] == 0)
            for k in range(t, min(slots, t + int(min_up[g]))):
                model.addConstr(u[g, k] >= start[g, t])
            for k in range(t, min(slots, t + int(min_down[g]))):
                model.addConstr(u[g, k] <= 1 - stop[g, t])
            u[g, t].Start = int(round(pred_u[g, t]))
            p[g, t].Start = min(max(float(pred_p[g, t]), float(pmin[g]) * pred_u[g, t]),
                                 float(pmax[g]) * pred_u[g, t])
            prev_status = int(initial_u[g]) if t == 0 else int(round(pred_u[g, t - 1]))
            start[g, t].Start = max(0, int(round(pred_u[g, t])) - prev_status)
            stop[g, t].Start = max(0, prev_status - int(round(pred_u[g, t])))

    for t in range(slots):
        model.addConstr(w[t] <= float(wind_available[t]))
        model.addConstr(s[t] <= float(solar_available[t]))
        if preserve_wind:
            model.addConstr(w[t] == float(np.clip(pred_w[t], 0.0, wind_available[t])))
        if preserve_solar:
            model.addConstr(s[t] == float(np.clip(pred_s[t], 0.0, solar_available[t])))
        model.addConstr(dw[t] >= w[t] - float(pred_w[t]))
        model.addConstr(dw[t] >= float(pred_w[t]) - w[t])
        model.addConstr(ds[t] >= s[t] - float(pred_s[t]))
        model.addConstr(ds[t] >= float(pred_s[t]) - s[t])
        model.addConstr(gp.quicksum(p[g, t] for g in range(g_count)) + w[t] + s[t] == float(load[t]))
        w[t].Start = min(max(float(pred_w[t]), 0.0), float(wind_available[t]))
        s[t].Start = min(max(float(pred_s[t]), 0.0), float(solar_available[t]))

    model.optimize()
    if model.SolCount == 0:
        status = model.Status
        model.dispose()
        if preserve_wind or preserve_solar:
            return None
        raise RuntimeError(f"Post-processing MILP has no feasible solution (Gurobi status {status}).")
    repaired_u = np.asarray([[round(u[g, t].X) for t in range(slots)] for g in range(g_count)], dtype=np.int8)
    repaired_p = np.asarray([[p[g, t].X for t in range(slots)] for g in range(g_count)], dtype=np.float64)
    repaired_w = np.asarray([w[t].X for t in range(slots)], dtype=np.float64)
    repaired_s = np.asarray([s[t].X for t in range(slots)], dtype=np.float64)
    model.dispose()
    return repaired_u, repaired_p, repaired_w, repaired_s, time.perf_counter() - started


def _full_day_ptdf_fallback(u0, p0, wind0, solar0, load, wind_available, solar_available,
                            pmin, pmax, constraints, initial_u, initial_p, remaining_up, remaining_down):
    """Final full-day feasibility repair using the selected deviation objective."""
    import gurobipy as gp
    from gurobipy import GRB

    g_count, slots = p0.shape
    A = constraints["ptdf_gen"]
    limits = constraints["line_limits"]
    model = gp.Model("full_day_ptdf_feasibility_repair")
    model.Params.OutputFlag = 0
    u = model.addVars(g_count, slots, vtype=GRB.BINARY, name="u")
    start = model.addVars(g_count, slots, vtype=GRB.BINARY, name="start")
    stop = model.addVars(g_count, slots, vtype=GRB.BINARY, name="stop")
    p = model.addVars(g_count, slots, lb=0.0, name="p")
    w = model.addVars(slots, lb=0.0, name="wind")
    s = model.addVars(slots, lb=0.0, name="solar")
    du = model.addVars(g_count, slots, lb=0.0, name="status_deviation")
    dp = model.addVars(g_count, slots, lb=0.0, name="power_deviation")
    dw = model.addVars(slots, lb=0.0, name="wind_deviation")
    ds = model.addVars(slots, lb=0.0, name="solar_deviation")
    power_scale, wind_scale, solar_scale = _metric_scales(constraints)
    objective = gp.quicksum(_deviation_cost(dp[g, t], power_scale, constraints)
                            / (g_count * slots)
                            for g in range(g_count) for t in range(slots))
    objective += gp.quicksum(_deviation_cost(dw[t], wind_scale, constraints) / slots
                             + _deviation_cost(ds[t], solar_scale, constraints) / slots
                             for t in range(slots))
    objective += gp.quicksum(du[g, t] / (g_count * slots * power_scale)
                             for g in range(g_count) for t in range(slots))
    model.setObjective(objective, GRB.MINIMIZE)

    for g in range(g_count):
        for t in range(slots):
            model.addConstr(p[g, t] >= float(pmin[g]) * u[g, t])
            model.addConstr(p[g, t] <= float(pmax[g]) * u[g, t])
            model.addConstr(dp[g, t] >= p[g, t] - float(p0[g, t]))
            model.addConstr(dp[g, t] >= float(p0[g, t]) - p[g, t])
            model.addConstr(du[g, t] >= u[g, t] - int(u0[g, t]))
            model.addConstr(du[g, t] >= int(u0[g, t]) - u[g, t])
            prev_u = int(initial_u[g]) if t == 0 else u[g, t - 1]
            prev_p = float(initial_p[g]) if t == 0 else p[g, t - 1]
            model.addConstr(u[g, t] - prev_u == start[g, t] - stop[g, t])
            model.addConstr(start[g, t] + stop[g, t] <= 1)
            model.addConstr(p[g, t] - prev_p <= float(constraints["ramp_up_mw"][g]) * prev_u
                            + float(pmax[g]) * start[g, t])
            model.addConstr(prev_p - p[g, t] <= float(constraints["ramp_down_mw"][g]) * u[g, t]
                            + float(pmax[g]) * stop[g, t])
            if t < int(remaining_up[g]):
                model.addConstr(u[g, t] == 1)
            if t < int(remaining_down[g]):
                model.addConstr(u[g, t] == 0)
            for k in range(t, min(slots, t + int(constraints["min_up_steps"][g]))):
                model.addConstr(u[g, k] >= start[g, t])
            for k in range(t, min(slots, t + int(constraints["min_down_steps"][g]))):
                model.addConstr(u[g, k] <= 1 - stop[g, t])

    for t in range(slots):
        model.addConstr(w[t] <= float(wind_available[t]))
        model.addConstr(s[t] <= float(solar_available[t]))
        model.addConstr(dw[t] >= w[t] - float(wind0[t]))
        model.addConstr(dw[t] >= float(wind0[t]) - w[t])
        model.addConstr(ds[t] >= s[t] - float(solar0[t]))
        model.addConstr(ds[t] >= float(solar0[t]) - s[t])
        model.addConstr(gp.quicksum(p[g, t] for g in range(g_count)) + w[t] + s[t]
                        == float(load[t]))
        for line in range(len(limits)):
            flow = gp.quicksum(float(A[line, g]) * p[g, t] for g in range(g_count))
            flow += float(constraints["ptdf_wind"][line]) * w[t]
            flow += float(constraints["ptdf_solar"][line]) * s[t]
            flow -= float(constraints["ptdf_load"][line]) * float(load[t])
            model.addConstr(flow <= float(limits[line]))
            model.addConstr(flow >= -float(limits[line]))

    model.optimize()
    if model.SolCount == 0:
        model.dispose()
        return None
    repaired_u = np.asarray([[round(u[g, t].X) for t in range(slots)] for g in range(g_count)], dtype=np.int8)
    repaired_p = np.asarray([[p[g, t].X for t in range(slots)] for g in range(g_count)])
    repaired_w = np.asarray([w[t].X for t in range(slots)])
    repaired_s = np.asarray([s[t].X for t in range(slots)])
    model.dispose()
    return repaired_u, repaired_p, repaired_w, repaired_s


def _legacy_local_ptdf_milp_day(u0, p0, wind, solar, load, wind_available, solar_available, pmin, pmax, constraints,
                         initial_u=None, initial_p=None, remaining_up=None, remaining_down=None,
                         risk_threshold=1.0, initial_top_k=8, max_rounds=3):
    import gurobipy as gp
    from gurobipy import GRB

    A = constraints["ptdf_gen"]
    limits = constraints["line_limits"]
    wind_available = np.asarray(wind_available, dtype=float)
    solar_available = np.asarray(solar_available, dtype=float)
    initial_u = np.zeros(len(pmin), dtype=np.int8) if initial_u is None else np.asarray(initial_u, dtype=np.int8)
    initial_p = np.zeros(len(pmin), dtype=float) if initial_p is None else np.asarray(initial_p, dtype=float)
    remaining_up = np.zeros(len(pmin), dtype=int) if remaining_up is None else np.asarray(remaining_up, dtype=int)
    remaining_down = np.zeros(len(pmin), dtype=int) if remaining_down is None else np.asarray(remaining_down, dtype=int)
    screen_started = time.perf_counter()
    flow = _line_flows(p0.T, wind, solar, load, constraints)
    rho = np.abs(flow) / limits[None, :]
    initial_risk_count = int(np.count_nonzero(rho > risk_threshold))
    initial_overload_count = int(np.count_nonzero(rho > 1.0 + 1e-6))
    if initial_overload_count == 0:
        return (u0.copy(), p0.copy(), wind.copy(), solar.copy(), float(np.max(rho)),
                initial_risk_count, initial_risk_count, 0, 0, risk_threshold,
                0.0, time.perf_counter() - screen_started, False)

    started = time.perf_counter()
    screen_seconds = time.perf_counter() - screen_started
    u_best, p_best = u0.copy(), p0.copy()
    wind_best, solar_best = wind.copy(), solar.copy()
    rounds_used = 0
    target_ratio_used = risk_threshold
    for round_id in range(max_rounds):
        screen_started = time.perf_counter()
        current_flow = _line_flows(p_best.T, wind_best, solar_best, load, constraints)
        current_rho = np.abs(current_flow) / limits[None, :]
        screen_seconds += time.perf_counter() - screen_started
        risky_pairs = np.argwhere(current_rho > 1.0 + 1e-6)
        if risky_pairs.size == 0:
            break
        top_k = A.shape[1] if round_id == max_rounds - 1 else min(A.shape[1], initial_top_k * (8 ** round_id))
        radius = p0.shape[1] if round_id == max_rounds - 1 else min(p0.shape[1] - 1, 8 ** round_id)
        target_ratio = 1.0 if round_id == max_rounds - 1 else risk_threshold
        target_ratio_used = target_ratio
        score = np.zeros(A.shape[1], dtype=float)
        for t, line in risky_pairs:
            line = int(line)
            flow_sign = 1.0 if current_flow[int(t), line] >= 0.0 else -1.0
            reference = float(np.mean(A[line, :]))
            for g in range(A.shape[1]):
                online = bool(u_best[g, int(t)])
                down_room = max(0.0, p_best[g, int(t)] - (pmin[g] if online else 0.0))
                up_room = max(0.0, pmax[g] - p_best[g, int(t)])
                useful_down = max(0.0, flow_sign * (A[line, g] - reference)) * down_room
                useful_up = max(0.0, flow_sign * (reference - A[line, g])) * up_room
                score[g] += useful_down + useful_up
        candidates = np.argsort(-score)[:top_k]
        risk_slots = sorted(set(int(t) for t in risky_pairs[:, 0]))
        adjust_slots = sorted({k for t in risk_slots
                               for k in range(max(0, t - radius), min(p0.shape[1], t + radius + 1))})

        model = gp.Model("local_ptdf_risk_repair")
        model.Params.OutputFlag = 0
        model.Params.MIPGap = 0.01
        u = model.addVars(len(candidates), p0.shape[1], vtype=GRB.BINARY, name="u")
        p = model.addVars(len(candidates), p0.shape[1], lb=0.0, name="p")
        start = model.addVars(len(candidates), p0.shape[1], vtype=GRB.BINARY, name="start")
        stop = model.addVars(len(candidates), p0.shape[1], vtype=GRB.BINARY, name="stop")
        dev = model.addVars(len(candidates), p0.shape[1], lb=0.0, name="dispatch_deviation")
        udev = model.addVars(len(candidates), p0.shape[1], lb=0.0, name="commitment_deviation")
        allow_renewable_adjustment = round_id == max_rounds - 1
        if allow_renewable_adjustment:
            w = model.addVars(adjust_slots, lb=0.0, name="wind")
            s = model.addVars(adjust_slots, lb=0.0, name="solar")
            dw = model.addVars(adjust_slots, lb=0.0, name="wind_deviation")
            ds = model.addVars(adjust_slots, lb=0.0, name="solar_deviation")
        objective = gp.quicksum(dev[i, t] / (A.shape[1] * p0.shape[1])
                                for i, _g in enumerate(candidates) for t in adjust_slots)
        objective += gp.quicksum(udev[i, t] / (A.shape[1] * p0.shape[1])
                                 for i, _g in enumerate(candidates) for t in adjust_slots)
        if allow_renewable_adjustment:
            objective += gp.quicksum(dw[t] / p0.shape[1] + ds[t] / p0.shape[1]
                                     for t in adjust_slots)
        model.setObjective(objective, GRB.MINIMIZE)

        for i, g in enumerate(candidates):
            for t in range(p0.shape[1]):
                if t not in adjust_slots:
                    model.addConstr(p[i, t] == float(p_best[g, t]))
                    model.addConstr(u[i, t] == int(u_best[g, t]))
                model.addConstr(p[i, t] >= float(pmin[g]) * u[i, t])
                model.addConstr(p[i, t] <= float(pmax[g]) * u[i, t])
                model.addConstr(dev[i, t] >= p[i, t] - float(p_best[g, t]))
                model.addConstr(dev[i, t] >= float(p_best[g, t]) - p[i, t])
                model.addConstr(udev[i, t] >= u[i, t] - int(u_best[g, t]))
                model.addConstr(udev[i, t] >= int(u_best[g, t]) - u[i, t])
                prev_u = int(initial_u[g]) if t == 0 else u[i, t - 1]
                prev_p = float(initial_p[g]) if t == 0 else p[i, t - 1]
                model.addConstr(u[i, t] - prev_u == start[i, t] - stop[i, t])
                model.addConstr(start[i, t] + stop[i, t] <= 1)
                model.addConstr(p[i, t] - prev_p <= float(constraints["ramp_up_mw"][g]) * prev_u
                                + float(pmax[g]) * start[i, t])
                model.addConstr(prev_p - p[i, t] <= float(constraints["ramp_down_mw"][g]) * u[i, t]
                                + float(pmax[g]) * stop[i, t])
                if t < int(remaining_up[g]):
                    model.addConstr(u[i, t] == 1)
                if t < int(remaining_down[g]):
                    model.addConstr(u[i, t] == 0)
                for k in range(t, min(p0.shape[1], t + int(constraints["min_up_steps"][g]))):
                    model.addConstr(u[i, k] >= start[i, t])
                for k in range(t, min(p0.shape[1], t + int(constraints["min_down_steps"][g]))):
                    model.addConstr(u[i, k] <= 1 - stop[i, t])

        for t in adjust_slots:
            # Preserve balance; renewable adjustments are enabled only after
            # generator-only neighborhood expansion reaches the full-day round.
            if allow_renewable_adjustment:
                model.addConstr(w[t] <= float(wind_available[t]))
                model.addConstr(s[t] <= float(solar_available[t]))
                model.addConstr(dw[t] >= w[t] - float(wind_best[t]))
                model.addConstr(dw[t] >= float(wind_best[t]) - w[t])
                model.addConstr(ds[t] >= s[t] - float(solar_best[t]))
                model.addConstr(ds[t] >= float(solar_best[t]) - s[t])
                model.addConstr(gp.quicksum(p[i, t] for i in range(len(candidates))) + w[t] + s[t]
                                == float(np.sum(p_best[candidates, t]) + wind_best[t] + solar_best[t]))
            else:
                model.addConstr(gp.quicksum(p[i, t] for i in range(len(candidates)))
                                == float(np.sum(p_best[candidates, t])))
            lines_t = [line for tt, line in risky_pairs if int(tt) == t]
            for line in set(lines_t):
                base = float(-load[t] * constraints["ptdf_load"][line])
                base += float(np.dot(A[line], p_best[:, t]))
                base -= float(np.dot(A[line, candidates], p_best[candidates, t]))
                expression = base + gp.quicksum(float(A[line, g]) * p[i, t]
                                                 for i, g in enumerate(candidates))
                if allow_renewable_adjustment:
                    expression += float(constraints["ptdf_wind"][line]) * w[t]
                    expression += float(constraints["ptdf_solar"][line]) * s[t]
                else:
                    expression += float(wind_best[t] * constraints["ptdf_wind"][line]
                                         + solar_best[t] * constraints["ptdf_solar"][line])
                model.addConstr(expression <= target_ratio * float(limits[line]))
                model.addConstr(expression >= -target_ratio * float(limits[line]))
        try:
            model.optimize()
            if model.SolCount:
                for i, g in enumerate(candidates):
                    for t in range(p0.shape[1]):
                        p_best[g, t] = p[i, t].X
                        u_best[g, t] = int(round(u[i, t].X))
                if allow_renewable_adjustment:
                    for t in adjust_slots:
                        wind_best[t] = w[t].X
                        solar_best[t] = s[t].X
                rounds_used = round_id + 1
        finally:
            model.dispose()

    fallback_used = False
    screen_started = time.perf_counter()
    flow_after_local = _line_flows(p_best.T, wind_best, solar_best, load, constraints)
    local_rho = np.abs(flow_after_local) / limits[None, :]
    screen_seconds += time.perf_counter() - screen_started
    if np.any(local_rho > 1.0 + 1e-6):
        fallback_started = time.perf_counter()
        fallback = _full_day_ptdf_fallback(
            u_best, p_best, wind_best, solar_best, load,
            wind_available, solar_available, pmin, pmax, constraints,
            initial_u, initial_p, remaining_up, remaining_down)
        screen_seconds += time.perf_counter() - fallback_started
        if fallback is not None:
            u_best, p_best, wind_best, solar_best = fallback
            fallback_used = True
            rounds_used += 1

    screen_started = time.perf_counter()
    final_flow = _line_flows(p_best.T, wind_best, solar_best, load, constraints)
    final_rho = np.abs(final_flow) / limits[None, :]
    screen_seconds += time.perf_counter() - screen_started
    remaining = int(np.count_nonzero(final_rho > risk_threshold))
    overloads = int(np.count_nonzero(final_rho > 1.0 + 1e-6))
    max_rho = float(np.max(final_rho))
    return (u_best, p_best, wind_best, solar_best, max_rho, initial_risk_count, remaining, overloads,
            rounds_used, target_ratio_used, time.perf_counter() - started, screen_seconds, fallback_used)


def _local_ptdf_lp_day(u0, p0, wind, solar, load, pmin, pmax, constraints,
                       initial_u, initial_p, remaining_up=None, remaining_down=None,
                       wind_available=None, solar_available=None,
                       risk_threshold=1.0, initial_top_k=8,
                       max_rounds=3, debug=False):
    """Repair >95% line loadings with fixed commitment and continuous redispatch."""
    import gurobipy as gp
    from gurobipy import GRB

    A = np.asarray(constraints["ptdf_gen"], dtype=float)
    limits = np.asarray(constraints["line_limits"], dtype=float)
    u0 = np.asarray(u0, dtype=np.int8)
    p0 = np.asarray(p0, dtype=float)
    wind, solar, load = map(lambda x: np.asarray(x, dtype=float), (wind, solar, load))
    wind_available = wind.copy() if wind_available is None else np.asarray(wind_available, dtype=float)
    solar_available = solar.copy() if solar_available is None else np.asarray(solar_available, dtype=float)
    pmin, pmax = np.asarray(pmin, dtype=float), np.asarray(pmax, dtype=float)
    initial_u, initial_p = np.asarray(initial_u, dtype=np.int8), np.asarray(initial_p, dtype=float)
    g_count, slots = p0.shape
    remaining_up = np.zeros(g_count, dtype=int) if remaining_up is None else np.asarray(remaining_up, dtype=int)
    remaining_down = np.zeros(g_count, dtype=int) if remaining_down is None else np.asarray(remaining_down, dtype=int)
    radii = (2, 12, slots)
    top_ks = (min(24, g_count), min(64, g_count), g_count)
    started = time.perf_counter()
    lp_seconds = 0.0
    screen_started = time.perf_counter()
    flow = _line_flows(p0.T, wind, solar, load, constraints)
    rho = np.abs(flow) / limits[None, :]
    risk_before = int(np.count_nonzero(rho > risk_threshold + 1e-6))
    max_rho = float(np.max(rho))
    screen_seconds = time.perf_counter() - screen_started
    if risk_before == 0:
        return (u0.copy(), p0.copy(), wind.copy(), solar.copy(), max_rho,
                0, 0, 0, risk_threshold, 0, 0.0, 0.0, screen_seconds, False)

    p_best = p0.copy()
    u_best = u0.copy()
    wind_best, solar_best = wind.copy(), solar.copy()
    rounds_used = 0
    target_used = risk_threshold
    last_risky_slots = []
    for round_id, (top_k, radius) in enumerate(zip(top_ks, radii)):
        screen_started = time.perf_counter()
        current_flow = _line_flows(p_best.T, wind_best, solar_best, load, constraints)
        current_rho = np.abs(current_flow) / limits[None, :]
        hard_capacity_round = round_id >= 3
        if hard_capacity_round:
            risky_pairs = np.argwhere(current_rho > 1.0 + 1e-6)
        else:
            risky_pairs = np.argwhere(current_rho > risk_threshold + 1e-6)
        screen_seconds += time.perf_counter() - screen_started
        if not risky_pairs.size:
            break
        risk_slots = sorted(set(int(t) for t in risky_pairs[:, 0]))
        last_risky_slots = risk_slots
        adjust_slots = (list(range(slots)) if radius >= slots else
                        sorted({k for t in risk_slots
                                for k in range(max(0, t - radius), min(slots, t + radius + 1))}))

        score = np.zeros(g_count, dtype=float)
        for t, line in risky_pairs:
            t, line = int(t), int(line)
            flow_direction = np.sign(current_flow[t, line])
            sensitivity_to_reduce = -flow_direction * A[line]
            online = u0[:, t].astype(bool)
            upward_room = np.where(online, np.maximum(pmax - p_best[:, t], 0.0), 0.0)
            downward_room = np.where(online, np.maximum(p_best[:, t] - pmin, 0.0), 0.0)
            score += (np.maximum(sensitivity_to_reduce, 0.0) * upward_room
                      + np.maximum(-sensitivity_to_reduce, 0.0) * downward_room)
        candidates = np.argsort(-score)[:top_k]

        model_build_started = time.perf_counter()
        model = gp.Model("ptdf_fixed_commitment_lp_repair")
        model.Params.OutputFlag = 0
        model.Params.Method = 1
        pvars = model.addVars([(int(g), int(t)) for g in candidates for t in adjust_slots],
                              lb=0.0, name="p")
        dev = model.addVars(pvars.keys(), lb=0.0, name="dispatch_deviation")
        wvars = model.addVars(adjust_slots, lb=0.0, name="wind")
        svars = model.addVars(adjust_slots, lb=0.0, name="solar")
        wdev = model.addVars(adjust_slots, lb=0.0, name="wind_deviation")
        sdev = model.addVars(adjust_slots, lb=0.0, name="solar_deviation")
        slot_count = max(len(adjust_slots), 1)
        power_scale, wind_scale, solar_scale = _metric_scales(constraints)
        model.setObjective(
            gp.quicksum(_deviation_cost(dev[key], power_scale, constraints)
                        / (g_count * slot_count) for key in pvars.keys())
            + gp.quicksum(_deviation_cost(wdev[t], wind_scale, constraints) / slot_count
                          + _deviation_cost(sdev[t], solar_scale, constraints) / slot_count
                          for t in adjust_slots),
            GRB.MINIMIZE)

        def p_at(g, t):
            key = (int(g), int(t))
            return pvars[key] if key in pvars else float(p_best[g, t])

        for g in candidates:
            g = int(g)
            for t in adjust_slots:
                key = (g, int(t))
                on = int(u0[g, t])
                model.addConstr(pvars[key] >= float(pmin[g]) * on)
                model.addConstr(pvars[key] <= float(pmax[g]) * on)
                model.addConstr(dev[key] >= pvars[key] - float(p_best[g, t]))
                model.addConstr(dev[key] >= float(p_best[g, t]) - pvars[key])
            ramp_transitions = sorted(
                {int(t) for t in adjust_slots if 0 < int(t) < slots}
                | {int(t) + 1 for t in adjust_slots if 0 < int(t) + 1 < slots}
            )
            for ramp_t in ramp_transitions:
                prev_u = int(initial_u[g]) if ramp_t == 0 else int(u0[g, ramp_t - 1])
                curr_u = int(u0[g, ramp_t])
                prev_p = float(initial_p[g]) if ramp_t == 0 else p_at(g, ramp_t - 1)
                curr_p = p_at(g, ramp_t)
                start = max(0, curr_u - prev_u)
                stop = max(0, prev_u - curr_u)
                model.addConstr(curr_p - prev_p <= float(constraints["ramp_up_mw"][g]) * prev_u
                                + float(pmax[g]) * start)
                model.addConstr(prev_p - curr_p <= float(constraints["ramp_down_mw"][g]) * curr_u
                                + float(pmax[g]) * stop)

        for t in adjust_slots:
            selected = [int(g) for g in candidates]
            fixed_generation = float(np.sum(p_best[:, t]) - np.sum(p_best[selected, t]))
            model.addConstr(wvars[t] <= float(wind_available[t]))
            model.addConstr(svars[t] <= float(solar_available[t]))
            if _preserve_renewable(constraints, "wind"):
                model.addConstr(wvars[t] == float(wind_best[t]))
            if _preserve_renewable(constraints, "solar"):
                model.addConstr(svars[t] == float(solar_best[t]))
            model.addConstr(wdev[t] >= wvars[t] - float(wind_best[t]))
            model.addConstr(wdev[t] >= float(wind_best[t]) - wvars[t])
            model.addConstr(sdev[t] >= svars[t] - float(solar_best[t]))
            model.addConstr(sdev[t] >= float(solar_best[t]) - svars[t])
            model.addConstr(fixed_generation + gp.quicksum(pvars[(g, t)] for g in selected)
                            + wvars[t] + svars[t] == float(load[t]))
        for t, line in risky_pairs:
            t, line = int(t), int(line)
            base = float(current_flow[t, line] - np.dot(A[line, candidates], p_best[candidates, t])
                         - constraints["ptdf_wind"][line] * wind_best[t]
                         - constraints["ptdf_solar"][line] * solar_best[t])
            expr = (base + gp.quicksum(float(A[line, g]) * pvars[(int(g), t)] for g in candidates)
                    + float(constraints["ptdf_wind"][line]) * wvars[t]
                    + float(constraints["ptdf_solar"][line]) * svars[t])
            target_ratio = 1.0
            model.addConstr(expr <= target_ratio * float(limits[line]))
            model.addConstr(expr >= -target_ratio * float(limits[line]))

        build_seconds = time.perf_counter() - model_build_started
        lp_started = time.perf_counter()
        model.optimize()
        lp_seconds += time.perf_counter() - lp_started
        rounds_used = round_id + 1
        feasible = model.SolCount > 0 and model.Status in (GRB.OPTIMAL, GRB.SUBOPTIMAL)
        if feasible:
            for (g, t), var in pvars.items():
                p_best[g, t] = var.X
            for t in adjust_slots:
                wind_best[t] = wvars[t].X
                solar_best[t] = svars[t].X
        model.dispose()
        if debug:
            print(f"PTDF local LP round={round_id + 1} top_k={top_k} radius={radius} "
                  f"risky_pairs={len(risky_pairs)} build={build_seconds:.2f}s "
                  f"solve={lp_seconds:.2f}s", flush=True)
        if feasible:
            screen_started = time.perf_counter()
            flow = _line_flows(p_best.T, wind_best, solar_best, load, constraints)
            rho = np.abs(flow) / limits[None, :]
            screen_seconds += time.perf_counter() - screen_started
            if hard_capacity_round:
                if not np.any(rho > 1.0 + 1e-6):
                    break
            elif not np.any(rho > risk_threshold + 1e-6):
                break

    screen_started = time.perf_counter()
    flow = _line_flows(p_best.T, wind_best, solar_best, load, constraints)
    rho = np.abs(flow) / limits[None, :]
    screen_seconds += time.perf_counter() - screen_started
    remaining = int(np.count_nonzero(rho > risk_threshold + 1e-6))
    last_risky_slots = sorted(set(int(t) for t in np.argwhere(rho > risk_threshold + 1e-6)[:, 0]))
    milp_seconds = 0.0
    fallback_used = False

    if remaining and np.any(rho > 1.0 + 1e-6):
        fallback_used = True
        fallback_plan = [
            (min(initial_top_k, g_count), 2, risk_threshold, risk_threshold),
            (min(64, g_count), 12, risk_threshold, risk_threshold),
            (min(128, g_count), 12, 1.0, 1.0),
            (g_count, 12, 1.0, 1.0),
            (g_count, slots, 1.0, 1.0),
        ]
        hard_pairs_seen = set()
        for fallback_round, (top_k, radius, fallback_target, trigger_threshold) in enumerate(fallback_plan):
            current_flow = _line_flows(p_best.T, wind_best, solar_best, load, constraints)
            current_rho = np.abs(current_flow) / limits[None, :]
            fallback_pairs = np.argwhere(current_rho > trigger_threshold + 1e-6)
            if not fallback_pairs.size:
                break
            if trigger_threshold >= 1.0:
                hard_pairs_seen.update((int(t), int(line)) for t, line in fallback_pairs)
                fallback_pairs = np.asarray(sorted(hard_pairs_seen), dtype=int)
            risk_slots = sorted(set(int(t) for t in fallback_pairs[:, 0]))
            adjust_slots = (list(range(slots)) if radius >= slots else
                            sorted({k for t in risk_slots
                                    for k in range(max(0, t - radius), min(slots, t + radius + 1))}))
            # Score online and offline units alike so a startup can enter the repair set.
            score = np.zeros(g_count, dtype=float)
            for t, line in fallback_pairs:
                t, line = int(t), int(line)
                flow_direction = np.sign(current_flow[t, line])
                sensitivity_to_reduce = -flow_direction * A[line]
                online = u0[:, t].astype(bool)
                upward_room = np.where(online, np.maximum(pmax - p_best[:, t], 0.0), pmax)
                downward_room = np.where(online, np.maximum(p_best[:, t] - pmin, 0.0), 0.0)
                score += (np.maximum(sensitivity_to_reduce, 0.0) * upward_room
                          + np.maximum(-sensitivity_to_reduce, 0.0) * downward_room)
            candidates = np.argsort(-score)[:top_k].astype(int).tolist()
            adjustable = set(adjust_slots)
            transition_slots = sorted(adjustable | {t + 1 for t in adjustable if t + 1 < slots})
            commitment_count = (len(candidates) if fallback_round >= 5
                                else min(len(candidates), max(16, top_k // 2)))
            commitment_candidates = candidates[:commitment_count]
            commitment_set = set(commitment_candidates)
            power_keys = [(g, t) for g in candidates for t in adjust_slots]
            commitment_keys = [(g, t) for g in commitment_candidates for t in adjust_slots]
            transition_keys = [(g, t) for g in commitment_candidates for t in transition_slots]

            model = gp.Model("ptdf_local_milp_fallback")
            model.Params.OutputFlag = 0
            model.Params.MIPGap = 0.01
            model.Params.MIPFocus = 1
            model.Params.Heuristics = 0.2
            u = model.addVars(commitment_keys, vtype=GRB.BINARY, name="u")
            p = model.addVars(power_keys, lb=0.0, name="p")
            start = model.addVars(transition_keys, vtype=GRB.BINARY, name="start")
            stop = model.addVars(transition_keys, vtype=GRB.BINARY, name="stop")
            dev = model.addVars(power_keys, lb=0.0, name="dispatch_deviation")
            udev = model.addVars(commitment_keys, lb=0.0, name="commitment_deviation")
            w = model.addVars(adjust_slots, lb=0.0, name="wind")
            s = model.addVars(adjust_slots, lb=0.0, name="solar")
            wdev = model.addVars(adjust_slots, lb=0.0, name="wind_deviation")
            sdev = model.addVars(adjust_slots, lb=0.0, name="solar_deviation")

            def u_at(g, t):
                key = (g, t)
                return u[key] if key in u else int(u0[g, t])

            def p_at(g, t):
                return p[(g, t)] if t in adjustable else float(p_best[g, t])

            power_scale, wind_scale, solar_scale = _metric_scales(constraints)
            model.setObjective(
                gp.quicksum(_deviation_cost(dev[key], power_scale, constraints)
                            / (g_count * slots) for key in power_keys)
                + gp.quicksum(float(max(pmax[g], 1.0)) * udev[(g, t)]
                              / (g_count * slots * power_scale) for g, t in commitment_keys)
                + gp.quicksum(_deviation_cost(wdev[t], wind_scale, constraints) / slots
                              + _deviation_cost(sdev[t], solar_scale, constraints) / slots
                              for t in adjust_slots),
                GRB.MINIMIZE)
            for g in candidates:
                for t in adjust_slots:
                    key = (g, t)
                    on = u[key] if g in commitment_set else int(u0[g, t])
                    pg = p[key]
                    model.addConstr(pg >= float(pmin[g]) * on)
                    model.addConstr(pg <= float(pmax[g]) * on)
                    model.addConstr(dev[key] >= pg - float(p_best[g, t]))
                    model.addConstr(dev[key] >= float(p_best[g, t]) - pg)
                    if g in commitment_set:
                        model.addConstr(udev[key] >= on - int(u0[g, t]))
                        model.addConstr(udev[key] >= int(u0[g, t]) - on)
                        on.Start = int(u0[g, t])
                    pg.Start = float(p_best[g, t])

                for t in transition_slots:
                    prev_u = int(initial_u[g]) if t == 0 else u_at(g, t - 1)
                    curr_u = u_at(g, t)
                    prev_p = float(initial_p[g]) if t == 0 else p_at(g, t - 1)
                    curr_p = p_at(g, t)
                    if g in commitment_set:
                        key = (g, t)
                        start_var, stop_var = start[key], stop[key]
                        model.addConstr(curr_u - prev_u == start_var - stop_var)
                        model.addConstr(start_var + stop_var <= 1)
                        if t < int(remaining_up[g]):
                            model.addConstr(curr_u == 1)
                        if t < int(remaining_down[g]):
                            model.addConstr(curr_u == 0)
                    else:
                        start_var = max(0, int(curr_u) - int(prev_u))
                        stop_var = max(0, int(prev_u) - int(curr_u))
                    model.addConstr(curr_p - prev_p <= float(constraints["ramp_up_mw"][g]) * prev_u
                                    + float(pmax[g]) * start_var)
                    model.addConstr(prev_p - curr_p <= float(constraints["ramp_down_mw"][g]) * curr_u
                                    + float(pmax[g]) * stop_var)
                    if g in commitment_set:
                        for k in range(t, min(slots, t + int(constraints["min_up_steps"][g]))):
                            model.addConstr(u_at(g, k) >= start_var)
                        for k in range(t, min(slots, t + int(constraints["min_down_steps"][g]))):
                            model.addConstr(u_at(g, k) <= 1 - stop_var)
                        prev_status = int(initial_u[g]) if t == 0 else int(u0[g, t - 1])
                        curr_status = int(u0[g, t])
                        start_var.Start = max(0, curr_status - prev_status)
                        stop_var.Start = max(0, prev_status - curr_status)

            for t in adjust_slots:
                model.addConstr(w[t] <= float(wind_available[t]))
                model.addConstr(s[t] <= float(solar_available[t]))
                if _preserve_renewable(constraints, "wind"):
                    model.addConstr(w[t] == float(wind_best[t]))
                if _preserve_renewable(constraints, "solar"):
                    model.addConstr(s[t] == float(solar_best[t]))
                model.addConstr(wdev[t] >= w[t] - float(wind_best[t]))
                model.addConstr(wdev[t] >= float(wind_best[t]) - w[t])
                model.addConstr(sdev[t] >= s[t] - float(solar_best[t]))
                model.addConstr(sdev[t] >= float(solar_best[t]) - s[t])
                fixed_generation = float(np.sum(p_best[:, t]) - np.sum(p_best[candidates, t]))
                model.addConstr(fixed_generation + gp.quicksum(p[g, t] for g in candidates)
                                + w[t] + s[t] == float(load[t]), name=f"balance_{t}")
                w[t].Start = float(wind_best[t])
                s[t].Start = float(solar_best[t])

            for t, line in fallback_pairs:
                t, line = int(t), int(line)
                base = float(current_flow[t, line] - np.dot(A[line, candidates], p_best[candidates, t])
                             - constraints["ptdf_wind"][line] * wind_best[t]
                             - constraints["ptdf_solar"][line] * solar_best[t])
                expr = (base + gp.quicksum(float(A[line, g]) * p[g, t] for g in candidates)
                        + float(constraints["ptdf_wind"][line]) * w[t]
                        + float(constraints["ptdf_solar"][line]) * s[t])
                model.addConstr(expr <= fallback_target * float(limits[line]), name=f"ptdf_pos_{line}_{t}")
                model.addConstr(expr >= -fallback_target * float(limits[line]), name=f"ptdf_neg_{line}_{t}")

            milp_started = time.perf_counter()
            model.optimize()
            milp_seconds += time.perf_counter() - milp_started
            if debug:
                print(f"PTDF local MILP top_k={top_k} radius={radius} target={fallback_target:.4f} "
                      f"status={model.Status} "
                      f"solutions={model.SolCount} slots={len(adjust_slots)} "
                      f"line_constraints={len(fallback_pairs)}", flush=True)
            if model.SolCount:
                for (g, t), var in u.items():
                    u_best[g, t] = int(round(var.X))
                for (g, t), var in p.items():
                    p_best[g, t] = var.X
                for t in adjust_slots:
                    wind_best[t] = w[t].X
                    solar_best[t] = s[t].X
            model.dispose()
            screen_started = time.perf_counter()
            updated_flow = _line_flows(p_best.T, wind_best, solar_best, load, constraints)
            updated_rho = np.abs(updated_flow) / limits[None, :]
            screen_seconds += time.perf_counter() - screen_started
            hard_overload_remains = bool(np.any(updated_rho > 1.0 + 1e-6))
            if not hard_overload_remains:
                break

    screen_started = time.perf_counter()
    flow = _line_flows(p_best.T, wind_best, solar_best, load, constraints)
    rho = np.abs(flow) / limits[None, :]
    screen_seconds += time.perf_counter() - screen_started
    remaining = int(np.count_nonzero(rho > risk_threshold + 1e-6))
    overloads = int(np.count_nonzero(rho > 1.0 + 1e-6))
    max_rho = float(np.max(rho))
    preserve_wind = _preserve_renewable(constraints, "wind")
    preserve_solar = _preserve_renewable(constraints, "solar")
    if overloads and (preserve_wind or preserve_solar):
        relaxed = dict(constraints)
        relaxed["preserve_renewable_predictions"] = {
            "wind": False,
            "solar": False if not preserve_wind else preserve_solar,
        }
        if relaxed["preserve_renewable_predictions"] == constraints.get(
                "preserve_renewable_predictions"):
            relaxed["preserve_renewable_predictions"] = {"wind": False, "solar": False}
        repaired = _local_ptdf_lp_day(
            u0, p0, wind, solar, load, pmin, pmax, relaxed, initial_u, initial_p,
            remaining_up, remaining_down, wind_available, solar_available,
            risk_threshold, initial_top_k, max_rounds, debug)
        return (*repaired[:10], repaired[10] + lp_seconds, repaired[11] + milp_seconds,
                repaired[12] + screen_seconds, True)
    return (u_best, p_best, wind_best, solar_best, max_rho, risk_before, remaining, overloads, risk_threshold,
            rounds_used, lp_seconds, milp_seconds, screen_seconds, fallback_used)


def repair_one_day(pred_u, pred_p, pred_w, pred_s, load, wind_available,
                   solar_available, pmin, pmax, constraints,
                   initial_u=None, initial_p=None, remaining_up=None, remaining_down=None,
                   debug=False):
    u1, p1, w1, s1, stage1_seconds = first_stage_day(
        pred_u, pred_p, pred_w, pred_s, load, wind_available, solar_available,
        pmin, pmax, constraints, initial_u, initial_p, remaining_up, remaining_down)
    (u2, p2, w2, s2, max_loading, risks_before, risks_after, overloads_after, risk_target,
     risk_rounds, lp_seconds, milp_seconds, screen_seconds, fallback_used) = _local_ptdf_lp_day(
        u1, p1, w1, s1, load, pmin, pmax, constraints, initial_u, initial_p,
        remaining_up, remaining_down, wind_available=wind_available,
        solar_available=solar_available, debug=debug)
    return {
        "commitment": u2,
        "power_mw": p2,
        "stage1_power_mw": p1,
        "wind_mw": w2,
        "solar_mw": s2,
        "stage1_milp_time_s": stage1_seconds,
        "ptdf_screen_time_s": screen_seconds,
        "stage2_lp_time_s": lp_seconds,
        "stage2_milp_time_s": milp_seconds,
        "stage2_time_s": lp_seconds + milp_seconds,
        "risk_line_slots_before": risks_before,
        "risk_line_slots_after": risks_after,
        "line_overload_slots_after": overloads_after,
        "risk_repair_rounds": risk_rounds,
        "risk_target_ratio_used": risk_target,
        "renewable_feasibility_fallback_used": fallback_used,
        "max_line_loading_ratio": max_loading,
    }
