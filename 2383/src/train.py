from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader

from src.data.dataset import ScenarioDataset
from src.models.gat_tcn_timemixer import GATTCNTimeMixer
from src.postprocess import repair_one_day


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def load_graph(raw_dir: Path):
    import pandas as pd
    branch = pd.read_csv(raw_dir / "branch.csv")
    bus = pd.read_csv(raw_dir / "bus.csv")
    bus_index = {int(v): i for i, v in enumerate(bus.bus_i)}
    src, dst, attrs = [], [], []
    for row in branch.itertuples(index=False):
        if int(row.fbus) not in bus_index or int(row.tbus) not in bus_index:
            raise ValueError("branch contains a bus absent from bus.csv")
        a, b = bus_index[int(row.fbus)], bus_index[int(row.tbus)]
        feat = [float(row.r), float(row.x), float(row.b_susc), float(row.limit), float(row.status)]
        src += [a, b]; dst += [b, a]; attrs += [feat, feat]
    edge_attr = torch.tensor(attrs, dtype=torch.float32)
    edge_attr = (edge_attr - edge_attr.mean(0, keepdim=True)) / (edge_attr.std(0, keepdim=True) + 1e-6)
    return torch.tensor([src, dst], dtype=torch.long), edge_attr


def run_epoch(model, loader, edge_index, edge_attr, optimizer, device, carbon_condition=0.0,
              gen_pmin=None, gen_pmax=None, renewable_loss_scales=(1.0, 1.0),
              loss_weights=None, train=True):
    model.train(train)
    loss_weights = loss_weights or {}
    sums = {"total": 0.0, "status": 0.0, "power": 0.0, "wind": 0.0, "solar": 0.0,
            "balance": 0.0}
    sample_count = 0
    for batch in loader:
        dynamic = batch["dynamic"].to(device)
        out = model(dynamic, batch["bus_static"].to(device), batch["gen_static"].to(device),
                    batch["gen_bus_index"][0].to(device), edge_index, edge_attr,
                    carbon_condition=torch.full((dynamic.shape[0],), float(carbon_condition), device=device),
                    gen_pmin=gen_pmin, gen_pmax=gen_pmax)
        if "status" not in batch:
            raise RuntimeError("Missing labels/solver_labels.npz. Run the real Gurobi label pipeline first.")
        batch_size = dynamic.shape[0]
        status_each = nn.functional.binary_cross_entropy_with_logits(
            out["status_logit"], batch["status"].to(device), reduction="none").mean(dim=(1, 2))
        pmax = gen_pmax.view(1, -1, 1).clamp_min(1.0)
        power_target = batch["power_mw"].to(device) / pmax
        power_each = nn.functional.huber_loss(
            out["power_norm"], power_target, reduction="none").mean(dim=(1, 2))
        ren_target = torch.stack([batch["wind_used_mw"], batch["solar_used_mw"]], dim=-1).to(device)
        available = batch["dynamic_raw"][:, :, 1:3].to(device)
        ren_pred = available * out["renewable_ratio"]
        wind_scale, solar_scale = renewable_loss_scales
        wind_each = nn.functional.huber_loss(
            ren_pred[:, :, 0] / wind_scale, ren_target[:, :, 0] / wind_scale,
            reduction="none").mean(dim=1)
        solar_each = nn.functional.huber_loss(
            ren_pred[:, :, 1] / solar_scale, ren_target[:, :, 1] / solar_scale,
            reduction="none").mean(dim=1)
        load = batch["dynamic_raw"][:, :, 0].to(device)
        balance_residual = out["power_mw"].sum(dim=1) + ren_pred.sum(dim=-1) - load
        balance_scale = load.abs().mean(dim=1, keepdim=True).clamp_min(1.0)
        balance_each = (balance_residual.abs() / balance_scale).mean(dim=1)
        total_each = (
            float(loss_weights.get("status_bce", 1.0)) * status_each
            + float(loss_weights.get("power_huber", 1.0)) * power_each
            + float(loss_weights.get("wind_huber", loss_weights.get("renewable_huber", 1.0))) * wind_each
            + float(loss_weights.get("solar_huber", loss_weights.get("renewable_huber", 1.0))) * solar_each
            + float(loss_weights.get("balance", 0.0)) * balance_each
        )
        loss = total_each.mean()
        if train:
            optimizer.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); optimizer.step()
        sums["total"] += float(total_each.detach().sum())
        sums["status"] += float(status_each.detach().sum())
        sums["power"] += float(power_each.detach().sum())
        sums["wind"] += float(wind_each.detach().sum())
        sums["solar"] += float(solar_each.detach().sum())
        sums["balance"] += float(balance_each.detach().sum())
        sample_count += batch_size
    return {key: value / max(sample_count, 1) for key, value in sums.items()}


def _sync_device(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _postprocess_batch(out, batch, device, gen_pmin, gen_pmax, commitment_threshold=0.5):
    """Apply bounded, deterministic output processing for reported predictions."""
    pmin = gen_pmin.view(1, -1, 1)
    pmax = gen_pmax.clamp_min(0.0).view(1, -1, 1)
    status_prob = torch.sigmoid(out["status_logit"])
    commitment = (status_prob >= commitment_threshold).to(out["power_mw"].dtype)
    raw_power = out["power_mw"].clamp_min(0.0)
    bounded_power = torch.minimum(out["power_if_on_mw"].clamp_min(0.0), pmax)
    bounded_power = torch.where(commitment > 0, torch.maximum(bounded_power, pmin), torch.zeros_like(bounded_power))
    available = batch["dynamic_raw"][:, :, 1:3].to(device).clamp_min(0.0)
    renewable = torch.minimum(torch.maximum(available * out["renewable_ratio"], torch.zeros_like(available)), available)
    return commitment, bounded_power, renewable, raw_power, available * out["renewable_ratio"], out["power_if_on_mw"]


def _apply_renewable_calibration(out, dynamic_raw, calibration):
    if not calibration:
        return out
    ratio = out["renewable_ratio"].clone()
    for index, name in enumerate(("wind", "solar")):
        params = calibration.get(name)
        if not params or not params.get("enabled", True):
            continue
        available = dynamic_raw[:, :, index + 1].clamp_min(0.0)
        raw_prediction = available * ratio[:, :, index]
        if params.get("kind") == "isotonic":
            x_thresholds = torch.as_tensor(params["x_thresholds"], device=raw_prediction.device,
                                           dtype=raw_prediction.dtype)
            y_thresholds = torch.as_tensor(params["y_thresholds"], device=raw_prediction.device,
                                           dtype=raw_prediction.dtype)
            if x_thresholds.numel() == 1:
                corrected = torch.full_like(raw_prediction, y_thresholds[0])
            else:
                indices = torch.searchsorted(x_thresholds, raw_prediction.contiguous()).clamp(
                    1, x_thresholds.numel() - 1)
                x0, x1 = x_thresholds[indices - 1], x_thresholds[indices]
                y0, y1 = y_thresholds[indices - 1], y_thresholds[indices]
                fraction = (raw_prediction - x0) / (x1 - x0).clamp_min(1e-8)
                corrected = y0 + fraction.clamp(0.0, 1.0) * (y1 - y0)
                corrected = torch.where(raw_prediction <= x_thresholds[0], y_thresholds[0], corrected)
                corrected = torch.where(raw_prediction >= x_thresholds[-1], y_thresholds[-1], corrected)
        elif params.get("kind") == "linear":
            corrected = raw_prediction + float(params["intercept_mw"])
            corrected = corrected + float(params["slope_per_mw"]) * available
        elif params.get("kind") == "knn_ratio":
            if index == 0:
                features = torch.stack([
                    raw_prediction / 1000.0,
                    available / 1000.0,
                    dynamic_raw[:, :, 0] / 20000.0,
                ], dim=-1)
            else:
                other_available = dynamic_raw[:, :, 1].clamp_min(0.0)
                resource_ratio = raw_prediction / available.clamp_min(1.0)
                net_load = dynamic_raw[:, :, 0] / available.clamp_min(1.0)
                other_ratio = other_available / available.clamp_min(1.0)
                slot = torch.arange(raw_prediction.shape[1], device=raw_prediction.device,
                                    dtype=raw_prediction.dtype)
                features = torch.stack([
                    resource_ratio, net_load, other_ratio,
                    available / 1000.0,
                    torch.sin(2.0 * torch.pi * slot / 72.0).expand_as(resource_ratio),
                    torch.cos(2.0 * torch.pi * slot / 72.0).expand_as(resource_ratio),
                ], dim=-1)
            mean = torch.as_tensor(params["feature_mean"], device=features.device,
                                   dtype=features.dtype)
            std = torch.as_tensor(params["feature_std"], device=features.device,
                                  dtype=features.dtype).clamp_min(1e-8)
            reference = torch.as_tensor(params["reference_features"], device=features.device,
                                        dtype=features.dtype)
            reference_target = torch.as_tensor(params["reference_ratio"], device=features.device,
                                               dtype=features.dtype)
            query = ((features - mean) / std).reshape(-1, features.shape[-1])
            reference = (reference - mean) / std
            distance = torch.cdist(query, reference).square()
            k = min(int(params.get("neighbors", 10)), reference.shape[0])
            nearest_distance, nearest_index = torch.topk(distance, k=k, largest=False, dim=1)
            temperature = (nearest_distance.mean(dim=1, keepdim=True)
                           * float(params.get("temperature_scale", 1.0))).clamp_min(1e-8)
            weights = torch.softmax(-nearest_distance / temperature, dim=1)
            corrected = (weights * reference_target[nearest_index]).sum(dim=1)
            corrected = corrected.view_as(raw_prediction) * available
        elif params.get("kind") in ("hist_gradient_boosting", "random_forest"):
            raw_dynamic = dynamic_raw.detach().cpu().numpy()
            solar_prediction = (raw_dynamic[:, :, 2]
                                * out["renewable_ratio"][:, :, 1].detach().cpu().numpy())
            wind_prediction = (raw_dynamic[:, :, 1]
                               * out["renewable_ratio"][:, :, 0].detach().cpu().numpy())
            generation = out["power_mw"].sum(dim=1).detach().cpu().numpy()
            on_count = torch.sigmoid(out["status_logit"]).sum(dim=1).detach().cpu().numpy()
            features = _solar_calibration_features(
                raw_dynamic, solar_prediction, wind_prediction, generation, on_count)
            estimator = params.get("estimator")
            if estimator is None:
                raise ValueError("Solar gradient-boosting calibration is missing its fitted estimator")
            prediction = estimator.predict(features.reshape(-1, features.shape[-1])).reshape(
                raw_prediction.shape)
            corrected = torch.as_tensor(prediction, device=raw_prediction.device,
                                         dtype=raw_prediction.dtype)
        else:
            raise ValueError(f"Unknown renewable calibration kind: {params.get('kind')}")
        corrected = torch.minimum(torch.clamp_min(corrected, 0.0), available)
        ratio[:, :, index] = torch.where(
            available > 1e-6, corrected / available.clamp_min(1e-6), 0.0)
    calibrated_out = dict(out)
    calibrated_out["renewable_ratio"] = ratio
    return calibrated_out


def _solar_calibration_features(dynamic_raw, solar_prediction, wind_prediction,
                                generation_prediction, commitment_count):
    """Known day-level inputs and base-model outputs for solar dispatch calibration."""
    raw = np.asarray(dynamic_raw, dtype=np.float64)
    solar_prediction = np.asarray(solar_prediction, dtype=np.float64)
    wind_prediction = np.asarray(wind_prediction, dtype=np.float64)
    generation_prediction = np.asarray(generation_prediction, dtype=np.float64)
    commitment_count = np.asarray(commitment_count, dtype=np.float64)
    load, wind_available, solar_available = raw[:, :, 0], raw[:, :, 1], raw[:, :, 2]
    slots = np.broadcast_to(np.arange(raw.shape[1], dtype=np.float64), load.shape)
    features = [
        solar_prediction / np.maximum(solar_available, 1.0),
        solar_available / 1000.0,
        wind_available / 1000.0,
        load / 20000.0,
        (load - wind_available - solar_available) / 20000.0,
        (load - wind_available) / 20000.0,
        wind_prediction / 1000.0,
        wind_prediction / np.maximum(wind_available, 1.0),
        generation_prediction / 20000.0,
        commitment_count / 100.0,
        np.sin(2.0 * np.pi * slots / 72.0),
        np.cos(2.0 * np.pi * slots / 72.0),
    ]
    for values, scale in ((solar_prediction, 1000.0), (solar_available, 1000.0),
                          (wind_available, 1000.0), (load, 20000.0)):
        features.extend([np.roll(values, shift=1, axis=1) / scale,
                         np.roll(values, shift=-1, axis=1) / scale])
    return np.stack(features, axis=-1)


def _calibration_metadata(calibration):
    return {name: {key: value for key, value in params.items() if key != "estimator"}
            if isinstance(params, dict) else params
            for name, params in calibration.items()}


def fit_renewable_calibration(model, loader, edge_index, edge_attr, device, carbon_condition,
                              gen_pmin, gen_pmax):
    """Fit clipped linear residual corrections using validation days only."""
    model.eval()
    values = {name: {"available": [], "raw": [], "target": [], "day": [],
                     "load": [], "other_available": [], "slot": [], "solar_features": []}
              for name in ("wind", "solar")}
    with torch.no_grad():
        for batch in loader:
            dynamic = batch["dynamic"].to(device)
            out = model(dynamic, batch["bus_static"].to(device), batch["gen_static"].to(device),
                        batch["gen_bus_index"][0].to(device), edge_index, edge_attr,
                        carbon_condition=torch.full((dynamic.shape[0],), float(carbon_condition), device=device),
                        gen_pmin=gen_pmin, gen_pmax=gen_pmax)
            available_all = batch["dynamic_raw"].to(device)[:, :, 1:3].cpu().numpy()
            dynamic_raw_all = batch["dynamic_raw"].cpu().numpy()
            raw_all = (batch["dynamic_raw"].to(device)[:, :, 1:3]
                       * out["renewable_ratio"]).cpu().numpy()
            solar_features = _solar_calibration_features(
                dynamic_raw_all,
                raw_all[:, :, 1], raw_all[:, :, 0],
                out["power_mw"].sum(dim=1).cpu().numpy(),
                torch.sigmoid(out["status_logit"]).sum(dim=1).cpu().numpy())
            targets = (batch["wind_used_mw"].cpu().numpy(),
                       batch["solar_used_mw"].cpu().numpy())
            day_ids = batch["day"].cpu().numpy()
            for index, (name, target) in enumerate(zip(("wind", "solar"), targets)):
                values[name]["available"].append(available_all[:, :, index].reshape(-1).astype(np.float64))
                values[name]["raw"].append(raw_all[:, :, index].reshape(-1).astype(np.float64))
                values[name]["target"].append(target.reshape(-1).astype(np.float64))
                values[name]["day"].append(np.repeat(day_ids, target.shape[1]))
                values[name]["load"].append(dynamic_raw_all[:, :, 0].reshape(-1).astype(np.float64))
                other_index = 2 if name == "wind" else 1
                values[name]["other_available"].append(
                    dynamic_raw_all[:, :, other_index].reshape(-1).astype(np.float64))
                values[name]["slot"].append(np.tile(
                    np.arange(target.shape[1], dtype=np.float64), target.shape[0]))
                if name == "solar":
                    values[name]["solar_features"].append(
                        solar_features.reshape(-1, solar_features.shape[-1]))

    def metrics(prediction, target):
        error = prediction - target
        return {"mae_mw": float(np.mean(np.abs(error))),
                "rmse_mw": float(np.sqrt(np.mean(error ** 2))),
                "bias_mw": float(np.mean(error))}

    from sklearn.isotonic import IsotonicRegression

    result = {"fit_split": "validation_only", "selection": "forward_chaining_by_day_mae",
              "formula": "validation-selected calibration clipped to [0, available]"}
    for name in ("wind", "solar"):
        available = np.concatenate(values[name]["available"])
        raw = np.concatenate(values[name]["raw"])
        current_target = np.concatenate(values[name]["target"])
        day_ids = np.concatenate(values[name]["day"])
        unique_days = np.sort(np.unique(day_ids))
        load = np.concatenate(values[name]["load"])
        other_available = np.concatenate(values[name]["other_available"])
        slot = np.concatenate(values[name]["slot"])
        if name == "wind":
            feature_values = np.column_stack([raw / 1000.0, available / 1000.0, load / 20000.0])
        else:
            feature_values = np.column_stack([
                raw / np.maximum(available, 1.0),
                load / np.maximum(available, 1.0),
                other_available / np.maximum(available, 1.0),
                available / 1000.0,
                np.sin(2.0 * np.pi * slot / 72.0),
                np.cos(2.0 * np.pi * slot / 72.0),
            ])
        active = available > (1e-6 if name == "solar" else 1.0)
        solar_features = (np.concatenate(values[name]["solar_features"])
                          if name == "solar" else None)
        split_points = sorted(set([max(1, int(len(unique_days) * fraction))
                                   for fraction in (0.4, 0.6, 0.8)]))
        cv_iso = np.zeros_like(raw)
        knn_candidates = [(neighbors, temperature_scale)
                          for neighbors in (3, 5, 8, 12, 20)
                          for temperature_scale in (0.5, 1.0, 2.0)]
        cv_knn = {candidate: np.zeros_like(raw) for candidate in knn_candidates}
        hgb_candidates = ([
            {"max_iter": 60, "max_leaf_nodes": 7, "l2_regularization": 10.0,
             "learning_rate": 0.06},
            {"max_iter": 100, "max_leaf_nodes": 15, "l2_regularization": 5.0,
             "learning_rate": 0.07},
            {"max_iter": 140, "max_leaf_nodes": 15, "l2_regularization": 10.0,
             "learning_rate": 0.05},
            {"max_iter": 100, "max_leaf_nodes": 31, "l2_regularization": 10.0,
             "learning_rate": 0.05},
        ] if name == "solar" else [])
        cv_hgb = {tuple(sorted(candidate.items())): np.zeros_like(raw)
                  for candidate in hgb_candidates}
        rf_candidates = ([
            {"n_estimators": 80, "min_samples_leaf": 5, "max_features": 0.85},
            {"n_estimators": 80, "min_samples_leaf": 10, "max_features": 0.85},
            {"n_estimators": 80, "min_samples_leaf": 20, "max_features": 0.85},
        ] if name == "solar" else [])
        cv_rf = {tuple(sorted(candidate.items())): np.zeros_like(raw)
                 for candidate in rf_candidates}
        cv_mask = np.zeros_like(raw, dtype=bool)
        for split in split_points:
            if split >= len(unique_days):
                continue
            fit_days = unique_days[:split]
            held_days = unique_days[split: min(split + max(1, len(unique_days) // 5),
                                               len(unique_days))]
            fit = np.isin(day_ids, fit_days) & active
            heldout = np.isin(day_ids, held_days) & active
            if not fit.any() or not heldout.any():
                continue
            model_cv = IsotonicRegression(y_min=0.0, y_max=float(np.max(available[fit])),
                                          out_of_bounds="clip")
            model_cv.fit(raw[fit], current_target[fit])
            cv_iso[heldout] = np.clip(model_cv.predict(raw[heldout]), 0.0, available[heldout])
            if name == "solar":
                from sklearn.ensemble import HistGradientBoostingRegressor
                for candidate in hgb_candidates:
                    key = tuple(sorted(candidate.items()))
                    model_hgb = HistGradientBoostingRegressor(
                        **candidate, random_state=42, early_stopping=False)
                    model_hgb.fit(solar_features[fit], current_target[fit])
                    cv_hgb[key][heldout] = np.clip(
                        model_hgb.predict(solar_features[heldout]), 0.0, available[heldout])
                from sklearn.ensemble import RandomForestRegressor
                for candidate in rf_candidates:
                    key = tuple(sorted(candidate.items()))
                    model_rf = RandomForestRegressor(
                        **candidate, n_jobs=-1, random_state=42)
                    model_rf.fit(solar_features[fit], current_target[fit])
                    cv_rf[key][heldout] = np.clip(
                        model_rf.predict(solar_features[heldout]), 0.0, available[heldout])
            mean = feature_values[fit].mean(axis=0)
            std = feature_values[fit].std(axis=0)
            std[std < 1e-8] = 1.0
            train_x = (feature_values[fit] - mean) / std
            query_x = (feature_values[heldout] - mean) / std
            distance = (np.sum(query_x ** 2, axis=1, keepdims=True)
                        + np.sum(train_x ** 2, axis=1)[None, :] - 2.0 * query_x @ train_x.T)
            target_ratio = np.clip(current_target[fit] / np.maximum(available[fit], 1.0), 0.0, 1.0)
            max_k = min(max(k for k, _ in knn_candidates), int(fit.sum()))
            nearest_all = np.argpartition(distance, max_k - 1, axis=1)[:, :max_k]
            nearest_distance_all = np.take_along_axis(distance, nearest_all, axis=1).clip(min=0.0)
            nearest_order = np.argsort(nearest_distance_all, axis=1)
            nearest_all = np.take_along_axis(nearest_all, nearest_order, axis=1)
            nearest_distance_all = np.take_along_axis(nearest_distance_all, nearest_order, axis=1)
            for neighbors, temperature_scale in knn_candidates:
                k = min(neighbors, int(fit.sum()))
                nearest = nearest_all[:, :k]
                nearest_distance = nearest_distance_all[:, :k]
                temperature = np.maximum(
                    nearest_distance.mean(axis=1, keepdims=True) * temperature_scale, 1e-8)
                weights = np.exp(-nearest_distance / temperature)
                ratio_prediction = np.sum(weights * target_ratio[nearest], axis=1) / np.maximum(
                    weights.sum(axis=1), 1e-12)
                cv_knn[(neighbors, temperature_scale)][heldout] = ratio_prediction * available[heldout]
            cv_mask |= heldout
        fitted = IsotonicRegression(y_min=0.0, y_max=float(np.max(available)),
                                    out_of_bounds="clip")
        fitted.fit(raw, current_target)
        calibrated = np.clip(fitted.predict(raw), 0.0, available)
        raw_metrics = metrics(raw[active], current_target[active])
        iso_metrics = metrics(calibrated[active], current_target[active])
        raw_cv_metrics = metrics(raw[cv_mask], current_target[cv_mask])
        knn_scores = {
            candidate: metrics(prediction[cv_mask], current_target[cv_mask])
            for candidate, prediction in cv_knn.items()
        }
        best_knn = min(knn_scores, key=lambda candidate: knn_scores[candidate]["mae_mw"])
        knn_metrics = knn_scores[best_knn]
        iso_cv_metrics = metrics(cv_iso[cv_mask], current_target[cv_mask])
        if name == "solar":
            hgb_scores = {
                candidate: metrics(prediction[cv_mask], current_target[cv_mask])
                for candidate, prediction in cv_hgb.items()
            }
            best_hgb = min(hgb_scores, key=lambda candidate: hgb_scores[candidate]["mae_mw"])
            hgb_metrics = hgb_scores[best_hgb]
            rf_scores = {
                candidate: metrics(prediction[cv_mask], current_target[cv_mask])
                for candidate, prediction in cv_rf.items()
            }
            best_rf = min(rf_scores, key=lambda candidate: rf_scores[candidate]["mae_mw"])
            rf_metrics = rf_scores[best_rf]
            candidate_scores = {"identity": raw_cv_metrics, "isotonic": iso_cv_metrics,
                                "knn_ratio": knn_metrics,
                                "hist_gradient_boosting": hgb_metrics,
                                "random_forest": rf_metrics}
            selected_kind = min(candidate_scores, key=lambda kind: candidate_scores[kind]["mae_mw"])
        else:
            hgb_scores, hgb_metrics, best_hgb = {}, None, None
            rf_scores, rf_metrics, best_rf = {}, None, None
            selected_kind = "knn_ratio" if knn_metrics["mae_mw"] < iso_cv_metrics["mae_mw"] else "isotonic"
            enabled = min(knn_metrics["mae_mw"], iso_cv_metrics["mae_mw"]) < metrics(
                raw[cv_mask], current_target[cv_mask])["mae_mw"]
            if not enabled:
                selected_kind = "identity"
        if selected_kind == "hist_gradient_boosting":
            from sklearn.ensemble import HistGradientBoostingRegressor
            final_estimator = HistGradientBoostingRegressor(
                **dict(best_hgb), random_state=42, early_stopping=False)
            final_estimator.fit(solar_features[active], current_target[active])
            final = {"enabled": True, "selected": "hist_gradient_boosting",
                     "kind": "hist_gradient_boosting", "estimator": final_estimator,
                     "feature_count": int(solar_features.shape[1]),
                     "validation_raw": raw_metrics, "validation_candidate": hgb_metrics,
                     "cross_validated_raw": raw_cv_metrics,
                     "cross_validated_candidate": hgb_metrics,
                     "cross_validated_isotonic": iso_cv_metrics,
                     "cross_validated_knn": knn_metrics,
                     "cross_validated_hist_gradient_boosting_grid": {
                         str(dict(candidate)): score for candidate, score in hgb_scores.items()},
                     "selected_parameters": dict(best_hgb),
                     "selection_metric": "forward_cv_daylight_mae_mw"}
        elif selected_kind == "random_forest":
            from sklearn.ensemble import RandomForestRegressor
            final_estimator = RandomForestRegressor(
                **dict(best_rf), n_jobs=-1, random_state=42)
            final_estimator.fit(solar_features[active], current_target[active])
            final = {"enabled": True, "selected": "random_forest",
                     "kind": "random_forest", "estimator": final_estimator,
                     "feature_count": int(solar_features.shape[1]),
                     "validation_raw": raw_metrics, "validation_candidate": rf_metrics,
                     "cross_validated_raw": raw_cv_metrics,
                     "cross_validated_candidate": rf_metrics,
                     "cross_validated_isotonic": iso_cv_metrics,
                     "cross_validated_knn": knn_metrics,
                     "cross_validated_hist_gradient_boosting": hgb_metrics,
                     "cross_validated_random_forest_grid": {
                         str(dict(candidate)): score for candidate, score in rf_scores.items()},
                     "selected_parameters": dict(best_rf),
                     "selection_metric": "forward_cv_daylight_mae_mw"}
        elif selected_kind == "knn_ratio":
            mean = feature_values[active].mean(axis=0)
            std = feature_values[active].std(axis=0)
            std[std < 1e-8] = 1.0
            final = {"enabled": True, "selected": "knn_ratio", "kind": "knn_ratio",
                     "neighbors": int(best_knn[0]), "temperature_scale": float(best_knn[1]),
                     "feature_mean": mean.tolist(), "feature_std": std.tolist(),
                     "reference_features": feature_values[active].tolist(),
                     "reference_ratio": np.clip(current_target[active] / available[active], 0.0, 1.0).tolist(),
                     "validation_raw": raw_metrics, "validation_candidate": knn_metrics,
                     "cross_validated_raw": metrics(raw[cv_mask], current_target[cv_mask]),
                     "cross_validated_candidate": knn_metrics,
                     "cross_validated_isotonic": iso_cv_metrics,
                     "cross_validated_knn_grid": {
                         f"k={candidate[0]},temperature={candidate[1]}": score
                         for candidate, score in knn_scores.items()},
                     "validation_selected": knn_metrics}
        elif selected_kind == "isotonic":
            final = {"enabled": True, "selected": "isotonic", "kind": "isotonic",
                     "x_thresholds": fitted.X_thresholds_.astype(float).tolist(),
                     "y_thresholds": fitted.y_thresholds_.astype(float).tolist(),
                     "validation_raw": raw_metrics, "validation_candidate": iso_metrics,
                     "cross_validated_raw": metrics(raw[cv_mask], current_target[cv_mask]),
                     "cross_validated_candidate": iso_cv_metrics,
                     "cross_validated_isotonic": iso_cv_metrics,
                     "validation_selected": iso_metrics}
        else:
            final = {"enabled": False, "selected": "identity", "kind": "identity",
                     "validation_raw": raw_metrics,
                     "cross_validated_raw": raw_cv_metrics,
                     "cross_validated_candidate": raw_cv_metrics,
                     "cross_validated_isotonic": iso_cv_metrics,
                     "cross_validated_knn": knn_metrics}
        result[name] = final
    return result


def fit_solar_calibrator_train_val(model, train_loader, val_loader, edge_index, edge_attr,
                                  device, carbon_condition, gen_pmin, gen_pmax):
    """Select on validation after fitting train-only, then refit on train+validation."""
    from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor

    def collect(loader):
        feature_rows, target_rows, available_rows = [], [], []
        with torch.no_grad():
            for batch in loader:
                dynamic = batch["dynamic"].to(device)
                out = model(
                    dynamic, batch["bus_static"].to(device), batch["gen_static"].to(device),
                    batch["gen_bus_index"][0].to(device), edge_index, edge_attr,
                    carbon_condition=torch.full((dynamic.shape[0],), float(carbon_condition), device=device),
                    gen_pmin=gen_pmin, gen_pmax=gen_pmax)
                raw = batch["dynamic_raw"].cpu().numpy()
                renewable = (batch["dynamic_raw"].to(device)[:, :, 1:3]
                             * out["renewable_ratio"]).cpu().numpy()
                features = _solar_calibration_features(
                    raw, renewable[:, :, 1], renewable[:, :, 0],
                    out["power_mw"].sum(dim=1).cpu().numpy(),
                    torch.sigmoid(out["status_logit"]).sum(dim=1).cpu().numpy())
                feature_rows.append(features.reshape(-1, features.shape[-1]))
                target_rows.append(batch["solar_used_mw"].numpy().reshape(-1))
                available_rows.append(raw[:, :, 2].reshape(-1))
        return tuple(np.concatenate(items).astype(np.float64)
                     if index != 0 else np.concatenate(items).astype(np.float64)
                     for index, items in enumerate((feature_rows, target_rows, available_rows)))

    train_x, train_y, train_available = collect(train_loader)
    val_x, val_y, val_available = collect(val_loader)
    train_active = train_available > 1e-6
    val_active = val_available > 1e-6
    candidates = [
        ("hist_gradient_boosting", {"max_iter": 100, "max_leaf_nodes": 15,
                                    "l2_regularization": 5.0, "learning_rate": 0.07}),
        ("hist_gradient_boosting", {"max_iter": 140, "max_leaf_nodes": 15,
                                    "l2_regularization": 10.0, "learning_rate": 0.05}),
        ("random_forest", {"n_estimators": 100, "min_samples_leaf": 5, "max_features": 0.85}),
        ("random_forest", {"n_estimators": 100, "min_samples_leaf": 10, "max_features": 0.85}),
        ("random_forest", {"n_estimators": 100, "min_samples_leaf": 20, "max_features": 0.85}),
    ]
    scored = []
    for kind, params in candidates:
        estimator = (HistGradientBoostingRegressor(**params, random_state=42, early_stopping=False)
                     if kind == "hist_gradient_boosting" else
                     RandomForestRegressor(**params, n_jobs=-1, random_state=42))
        estimator.fit(train_x[train_active], train_y[train_active])
        prediction = np.clip(estimator.predict(val_x[val_active]), 0.0, val_available[val_active])
        error = prediction - val_y[val_active]
        score = {"mae_mw": float(np.mean(np.abs(error))),
                 "rmse_mw": float(np.sqrt(np.mean(error ** 2))),
                 "bias_mw": float(np.mean(error))}
        scored.append((score["mae_mw"], kind, params, score))
    _, best_kind, best_params, best_score = min(scored, key=lambda item: item[0])
    final_x = np.concatenate([train_x[train_active], val_x[val_active]])
    final_y = np.concatenate([train_y[train_active], val_y[val_active]])
    final_estimator = (HistGradientBoostingRegressor(
        **best_params, random_state=42, early_stopping=False)
        if best_kind == "hist_gradient_boosting" else
        RandomForestRegressor(**best_params, n_jobs=-1, random_state=42))
    final_estimator.fit(final_x, final_y)
    raw_prediction = np.clip(val_x[val_active, 0] * val_available[val_active],
                             0.0, val_available[val_active])
    raw_error = raw_prediction - val_y[val_active]
    return {
        "enabled": True, "selected": best_kind, "kind": best_kind,
        "estimator": final_estimator, "feature_count": int(train_x.shape[1]),
        "selected_parameters": best_params,
        "fit_split": "training_plus_validation",
        "selection_split": "training_fit_validation_select",
        "selection_metric": "validation_daylight_mae_mw",
        "validation_raw": {"mae_mw": float(np.mean(np.abs(raw_error))),
                           "rmse_mw": float(np.sqrt(np.mean(raw_error ** 2))),
                           "bias_mw": float(np.mean(raw_error))},
        "validation_candidate": best_score,
        "cross_validated_raw": {"mae_mw": float(np.mean(np.abs(raw_error))),
                                "rmse_mw": float(np.sqrt(np.mean(raw_error ** 2))),
                                "bias_mw": float(np.mean(raw_error))},
        "cross_validated_candidate": best_score,
        "validation_candidate_grid": {
            f"{kind}:{params}": score for _, kind, params, score in scored},
    }


def load_dispatch_constraints(raw_dir, gen):
    """Load branch PTDF limits and bus allocation weights used for Gurobi labels."""
    import pandas as pd

    bus = pd.read_csv(raw_dir / "bus.csv")
    branch = pd.read_csv(raw_dir / "branch.csv")
    ptdf = pd.read_csv(raw_dir / "ptdf.csv", header=None).to_numpy(dtype=np.float64)
    bus_index = {int(bus_id): i for i, bus_id in enumerate(bus.bus_i)}
    gen_bus = np.asarray([bus_index[int(bus_id)] for bus_id in gen.bus], dtype=np.int64)
    mapping = pd.read_csv(raw_dir / "bus_spatial_mapping.csv").set_index("bus_i").reindex(bus.bus_i)
    weights = {name: mapping[name].to_numpy(dtype=np.float64)
               for name in ("load_weight", "wind_weight", "solar_weight")}
    if ptdf.shape != (len(branch), len(bus)):
        raise ValueError(f"PTDF shape {ptdf.shape}; expected {(len(branch), len(bus))}")
    return {
        "ptdf_gen": ptdf[:, gen_bus],
        "ptdf_load": ptdf @ weights["load_weight"],
        "ptdf_wind": ptdf @ weights["wind_weight"],
        "ptdf_solar": ptdf @ weights["solar_weight"],
        "line_limits": branch.limit.to_numpy(dtype=np.float64),
        "dt_hours": 1.0 / 3.0,
        "ramp_up_mw": np.maximum(0.0, gen.rup.to_numpy(dtype=np.float64) / 3.0),
        "ramp_down_mw": np.maximum(0.0, gen.rdown.to_numpy(dtype=np.float64) / 3.0),
        "min_up_steps": np.maximum(1, np.ceil(gen.tgon.to_numpy(dtype=np.float64) * 3.0 - 1e-9).astype(int)),
        "min_down_steps": np.maximum(1, np.ceil(gen.tgoff.to_numpy(dtype=np.float64) * 3.0 - 1e-9).astype(int)),
    }


def _previous_day_boundary(day, labels, constraints):
    """Match Gurobi's independent daily solves: every day starts all-off."""
    g_count = len(constraints["min_up_steps"])
    return {"initial_u": np.zeros(g_count, dtype=np.int8),
            "initial_p": np.zeros(g_count, dtype=np.float64),
            "remaining_up": np.zeros(g_count, dtype=np.int32),
            "remaining_down": np.zeros(g_count, dtype=np.int32)}


def tune_commitment_thresholds(model, loader, edge_index, edge_attr, device, carbon_condition,
                               gen_pmin, gen_pmax, output_dir=None):
    """Choose per-generator 0/1 thresholds by validation accuracy only."""
    import pandas as pd

    model.eval()
    logits, targets = [], []
    with torch.no_grad():
        for batch in loader:
            dynamic = batch["dynamic"].to(device)
            out = model(dynamic, batch["bus_static"].to(device), batch["gen_static"].to(device),
                        batch["gen_bus_index"][0].to(device), edge_index, edge_attr,
                        carbon_condition=torch.full((dynamic.shape[0],), float(carbon_condition), device=device),
                        gen_pmin=gen_pmin, gen_pmax=gen_pmax)
            logits.append(out["status_logit"].detach().cpu().numpy())
            targets.append(batch["status"].cpu().numpy().round().astype(np.int8))
    logits = np.concatenate(logits, axis=0).transpose(1, 0, 2).reshape(len(gen_pmin), -1)
    targets = np.concatenate(targets, axis=0).transpose(1, 0, 2).reshape(len(gen_pmin), -1)
    thresholds = np.full(len(gen_pmin), 0.5, dtype=np.float32)
    for g in range(len(gen_pmin)):
        prob = 1.0 / (1.0 + np.exp(-np.clip(logits[g], -40, 40)))
        order = np.argsort(prob)
        sorted_prob = prob[order]
        sorted_y = targets[g, order]
        positives = int(sorted_y.sum())
        # Candidate boundaries are between consecutive validation probabilities.
        negatives = sorted_y.size - positives
        positive_prefix = np.cumsum(sorted_y == 1)
        negative_prefix = np.cumsum(sorted_y == 0)
        # Values at or below a boundary are classified off; values above it on.
        errors = positive_prefix[:-1] + (negatives - negative_prefix[:-1])
        candidates = np.flatnonzero(sorted_prob[:-1] != sorted_prob[1:])
        if candidates.size:
            best_error = errors[candidates].min()
            best_candidates = candidates[errors[candidates] == best_error]
            mids = (sorted_prob[best_candidates] + sorted_prob[best_candidates + 1]) * 0.5
            thresholds[g] = mids[np.argmin(np.abs(mids - 0.5))]
    pred = (1.0 / (1.0 + np.exp(-np.clip(logits, -40, 40))) >= thresholds[:, None]).astype(np.int8)
    rows = []
    for g in range(len(gen_pmin)):
        tp = int(np.sum((pred[g] == 1) & (targets[g] == 1)))
        fp = int(np.sum((pred[g] == 1) & (targets[g] == 0)))
        fn = int(np.sum((pred[g] == 0) & (targets[g] == 1)))
        rows.append({"generator_index_1based": g + 1, "threshold": thresholds[g],
                     "validation_accuracy": float(np.mean(pred[g] == targets[g])),
                     "validation_positive_rate": float(targets[g].mean()),
                     "precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1)})
    if output_dir is not None:
        pd.DataFrame(rows).to_csv(output_dir / "commitment_thresholds.csv", index=False, encoding="utf-8-sig")
    return torch.as_tensor(thresholds, dtype=torch.float32, device=device), float(np.mean(pred == targets))


def evaluate_postprocessed_metrics(model, loader, edge_index, edge_attr, device,
                                   carbon_condition, gen_pmin, gen_pmax,
                                   dispatch_constraints, commitment_thresholds=None):
    """Evaluate fast, physical-unit validation metrics after head-level projection."""
    model.eval()
    power_values, wind_values, solar_values, solar_available_values = [], [], [], []
    power_targets, wind_targets, solar_targets = [], [], []
    with torch.no_grad():
        for batch in loader:
            dynamic = batch["dynamic"].to(device)
            out = model(dynamic, batch["bus_static"].to(device), batch["gen_static"].to(device),
                        batch["gen_bus_index"][0].to(device), edge_index, edge_attr,
                        carbon_condition=torch.full((dynamic.shape[0],), float(carbon_condition), device=device),
                        gen_pmin=gen_pmin, gen_pmax=gen_pmax)
            commitment, bounded_power, renewable, _, _, _ = _postprocess_batch(
                out, batch, device, gen_pmin, gen_pmax,
                0.5 if commitment_thresholds is None else commitment_thresholds.view(1, -1, 1))
            wind_values.append(renewable[:, :, 0].cpu().numpy())
            solar_values.append(renewable[:, :, 1].cpu().numpy())
            solar_available_values.append(batch["dynamic_raw"][:, :, 2].cpu().numpy())
            power_values.append(bounded_power.cpu().numpy())
            power_targets.append(batch["power_mw"].cpu().numpy())
            wind_targets.append(batch["wind_used_mw"].cpu().numpy())
            solar_targets.append(batch["solar_used_mw"].cpu().numpy())

    power_pred = np.concatenate(power_values)
    wind_pred, solar_pred = map(np.concatenate, (wind_values, solar_values))
    power_targets, wind_targets, solar_targets = map(np.concatenate, (power_targets, wind_targets, solar_targets))
    solar_available_values = np.concatenate(solar_available_values)
    result = {}
    for name, pred, truth in (("power", power_pred, power_targets),
                              ("wind", wind_pred, wind_targets),
                              ("solar", solar_pred, solar_targets)):
        err = np.asarray(pred, dtype=np.float64) - np.asarray(truth, dtype=np.float64)
        result[f"{name}_mae_mw"] = float(np.mean(np.abs(err)))
        result[f"{name}_rmse_mw"] = float(np.sqrt(np.mean(err ** 2)))
        if name == "solar":
            daylight = solar_available_values > 1e-6
            daylight_error = err[daylight]
            result["solar_daylight_mae_mw"] = float(np.mean(np.abs(daylight_error)))
            result["solar_daylight_rmse_mw"] = float(np.sqrt(np.mean(daylight_error ** 2)))
    return result


def project_power_to_balance(preferred, commitment, status_prob, load, wind, solar, pmin, pmax):
    """Enforce commitment bounds and exact system power balance per slot."""
    B, G, T = preferred.shape
    p = np.zeros_like(preferred, dtype=np.float32)
    u = commitment.astype(np.int8).copy()
    residual = np.zeros((B, T), dtype=np.float32)
    pmin = np.asarray(pmin, dtype=np.float64)
    pmax = np.asarray(pmax, dtype=np.float64)
    for b in range(B):
        for t in range(T):
            target = max(0.0, float(load[b, t] - wind[b, t] - solar[b, t]))
            active = u[b, :, t].astype(bool)
            # Restore enough forecast-off capacity to make balance feasible.
            if target > float(np.sum(pmax[active])):
                candidates = np.flatnonzero(~active & (pmax > 0))
                order = candidates[np.argsort(-status_prob[b, candidates, t])]
                for g in order:
                    active[g] = True
                    if target <= float(np.sum(pmax[active])):
                        break
            lower = np.where(active, pmin, 0.0)
            upper = np.where(active, pmax, 0.0)
            u[b, :, t] = active.astype(np.int8)
            if target < lower.sum() - 1e-5:
                # Turn off the least-confident online units until minimum output
                # fits the renewable-adjusted net load.
                online = np.flatnonzero(active)
                for g in online[np.argsort(status_prob[b, online, t])]:
                    active[g] = False
                    if target >= float(np.sum(pmin[active])) - 1e-5:
                        break
                lower = np.where(active, pmin, 0.0)
                upper = np.where(active, pmax, 0.0)
                u[b, :, t] = active.astype(np.int8)
            if target > upper.sum() + 1e-5:
                # It is physically impossible to meet this target with the
                # predicted fleet; add all remaining units as a final repair.
                active[:] = True
                lower = pmin.copy()
                upper = pmax.copy()
                u[b, :, t] = 1
            lo, hi = -float(np.max(pmax)) * 2, float(np.max(pmax)) * 2
            base = np.asarray(preferred[b, :, t], dtype=np.float64)
            # Euclidean projection: p_g = clip(base_g + lambda, Pmin*u, Pmax*u).
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                candidate = np.clip(base + mid, lower, upper)
                if candidate.sum() < target:
                    lo = mid
                else:
                    hi = mid
            result = np.clip(base + 0.5 * (lo + hi), lower, upper)
            # Add units if the classifier's lower bounds left a capacity deficit.
            if result.sum() < target - 1e-3 and not np.any(u[b, :, t] == 0):
                pass
            p[b, :, t] = result.astype(np.float32)
            residual[b, t] = abs(float(result.sum() - target))
    return u, p, residual


def repair_ptdf_dispatch(p, u, load, wind, solar, pmin, pmax, constraints, max_iterations=30):
    """Repair the largest PTDF overloads using balance-preserving transfers."""
    A = constraints["ptdf_gen"]
    limits = constraints["line_limits"]
    line_load = constraints["ptdf_load"]
    line_wind = constraints["ptdf_wind"]
    line_solar = constraints["ptdf_solar"]
    B, G, T = p.shape
    out = p.astype(np.float64, copy=True)
    overloads = np.zeros((B, T), dtype=np.float32)
    feasible = np.zeros((B, T), dtype=np.int8)
    for b in range(B):
        for t in range(T):
            lower = u[b, :, t].astype(np.float64) * pmin
            upper = u[b, :, t].astype(np.float64) * pmax
            q = out[b, :, t]
            for _ in range(max_iterations):
                flow = A @ q + line_wind * wind[b, t] + line_solar * solar[b, t] - line_load * load[b, t]
                excess = np.abs(flow) - limits
                line = int(np.argmax(excess))
                if excess[line] <= 1e-4:
                    break
                signed = 1.0 if flow[line] > limits[line] else -1.0
                donors = np.flatnonzero(q > lower + 1e-6)
                receivers = np.flatnonzero(upper > q + 1e-6)
                if not len(donors) or not len(receivers):
                    break
                line_sensitivity = A[line]
                sens = signed * (line_sensitivity[donors, None] - line_sensitivity[None, receivers])
                capacity = np.minimum((q[donors] - lower[donors])[:, None],
                                      (upper[receivers] - q[receivers])[None, :])
                score = np.where(sens > 1e-9, sens * capacity, -np.inf)
                flat = int(np.argmax(score))
                if not np.isfinite(score.reshape(-1)[flat]):
                    break
                i, j = np.unravel_index(flat, score.shape)
                amount = min(float(excess[line] / max(sens[i, j], 1e-9)), float(capacity[i, j]))
                q[donors[i]] -= amount
                q[receivers[j]] += amount
            final_flow = A @ q + line_wind * wind[b, t] + line_solar * solar[b, t] - line_load * load[b, t]
            overloads[b, t] = max(0.0, float(np.max(np.abs(final_flow) - limits)))
            if overloads[b, t] > 1e-3:
                projected = _strict_ptdf_projection(
                    q, u[b, :, t], load[b, t], wind[b, t], solar[b, t],
                    pmin, pmax, constraints)
                if projected is not None:
                    q = projected
                    u[b, :, t] = (q >= np.maximum(pmin * 0.5, 1e-4)).astype(np.int8)
                    final_flow = A @ q + line_wind * wind[b, t] + line_solar * solar[b, t] - line_load * load[b, t]
                    overloads[b, t] = max(0.0, float(np.max(np.abs(final_flow) - limits)))
            feasible[b, t] = int(overloads[b, t] <= 1e-3)
            out[b, :, t] = q
    return out.astype(np.float32), overloads, feasible


def _strict_ptdf_projection(preferred, commitment, load, wind, solar, pmin, pmax, constraints):
    """Solve a sparse-cut LP that minimizes dispatch movement under PTDF lines.

    The heuristic repair has already reduced overloads. Only the most violated
    lines are added to the LP, which keeps inference practical on 2,896-line
    networks while enforcing the binding constraints that matter.
    """
    from scipy.optimize import linprog
    from scipy.sparse import eye, hstack, vstack, csr_matrix

    A_full = np.asarray(constraints["ptdf_gen"], dtype=np.float64)
    n_lines, n_gen = A_full.shape
    base = (constraints["ptdf_wind"] * wind + constraints["ptdf_solar"] * solar
            - constraints["ptdf_load"] * load)
    limits = constraints["line_limits"]
    identity = eye(n_gen, format="csr")
    zero_gen = csr_matrix((n_gen, n_gen))
    pref = np.asarray(preferred, dtype=np.float64)
    # Variables are [dispatch, absolute_deviation]. Add up to three batches of
    # the most violated lines, rather than constructing a dense all-line LP.
    initial_flow = A_full @ pref + base
    cuts = set(np.argsort(-(np.abs(initial_flow) - limits))[-12:].tolist())
    c = np.r_[np.zeros(n_gen), np.ones(n_gen)]
    aeq = hstack([np.ones((1, n_gen)), csr_matrix((1, n_gen))]).tocsr()
    target = float(load - wind - solar)
    lower = np.asarray(commitment, dtype=np.float64) * pmin
    upper = np.asarray(commitment, dtype=np.float64) * pmax
    for _ in range(3):
        cut_index = np.asarray(sorted(cuts), dtype=np.int64)
        A = csr_matrix(A_full[cut_index])
        zero_line = csr_matrix((len(cut_index), n_gen))
        line_ub = vstack([hstack([A, zero_line]), hstack([-A, zero_line])])
        dev_ub = vstack([hstack([identity, -identity]), hstack([-identity, -identity])])
        aub = vstack([line_ub, dev_ub]).tocsr()
        bline = np.r_[limits[cut_index] - base[cut_index], limits[cut_index] + base[cut_index]]
        bub = np.r_[bline, pref, -pref]
        bounds = list(zip(lower, upper)) + [(0.0, None)] * n_gen
        result = linprog(c, A_ub=aub, b_ub=bub, A_eq=aeq, b_eq=[target],
                         bounds=bounds, method="highs")
        if not result.success:
            bounds = list(zip(np.zeros(n_gen), pmax)) + [(0.0, None)] * n_gen
            result = linprog(c, A_ub=aub, b_ub=bub, A_eq=aeq, b_eq=[target],
                             bounds=bounds, method="highs")
        if not result.success:
            return None
        candidate = result.x[:n_gen]
        violation = np.abs(A_full @ candidate + base) - limits
        new_lines = np.flatnonzero(violation > 1e-3)
        if not len(new_lines):
            return candidate
        new_lines = new_lines[np.argsort(-violation[new_lines])[:12]]
        old_size = len(cuts)
        cuts.update(int(v) for v in new_lines)
        if len(cuts) == old_size:
            return candidate
    return candidate


def _metric_row(name, prediction, target):
    pred = np.asarray(prediction, dtype=np.float64).reshape(-1)
    truth = np.asarray(target, dtype=np.float64).reshape(-1)
    error = pred - truth
    denominator = np.maximum(np.abs(truth), 1.0)
    smape_denominator = np.abs(pred) + np.abs(truth) + 1e-6
    total_var = np.sum((truth - truth.mean()) ** 2)
    return {
        "target": name,
        "count": int(truth.size),
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error ** 2))),
        "mape_percent": float(np.mean(np.abs(error) / denominator) * 100.0),
        "smape_percent": float(np.mean(2.0 * np.abs(error) / smape_denominator) * 100.0),
        "r2": float(1.0 - np.sum(error ** 2) / total_var) if total_var > 1e-12 else float("nan"),
    }


def _masked_metric_row(name, prediction, target, mask):
    prediction = np.asarray(prediction, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    if prediction.shape != target.shape or mask.shape != target.shape:
        raise ValueError(f"{name}: prediction, target, and mask shapes must match")
    return _metric_row(name, prediction[mask], target[mask])


def evaluate_test_set(model, loader, edge_index, edge_attr, device, carbon_condition,
                      gen_pmin, gen_pmax, project_dir, test_days, output_dir,
                      commitment_thresholds, dispatch_constraints, boundary_labels=None,
                      renewable_calibration=None):
    """Generate test predictions, metrics, and inference timing after best checkpoint."""
    import pandas as pd

    model.eval()
    day_values, power_pred, power_post, power_true = [], [], [], []
    commitment_pred, commitment_prob, commitment_true, power_if_on_values = [], [], [], []
    load_input, wind_available_input, solar_available_input = [], [], []
    wind_pred, wind_calibrated_pred, wind_post, wind_true = [], [], [], []
    solar_pred, solar_calibrated_pred, solar_post, solar_true = [], [], [], []
    sample_seconds = []
    with torch.no_grad():
        for batch in loader:
            _sync_device(device)
            sample_start = time.perf_counter()
            dynamic = batch["dynamic"].to(device)
            out = model(dynamic, batch["bus_static"].to(device), batch["gen_static"].to(device),
                        batch["gen_bus_index"][0].to(device), edge_index, edge_attr,
                        carbon_condition=torch.full((dynamic.shape[0],), float(carbon_condition), device=device),
                        gen_pmin=gen_pmin, gen_pmax=gen_pmax)
            raw_available = batch["dynamic_raw"][:, :, 1].to(device).clamp_min(0.0)
            raw_wind_prediction = raw_available * out["renewable_ratio"][:, :, 0]
            dynamic_raw = batch["dynamic_raw"].to(device)
            calibrated_out = _apply_renewable_calibration(out, dynamic_raw, renewable_calibration)
            calibrated_renewable_prediction = dynamic_raw[:, :, 1:3] * calibrated_out["renewable_ratio"]
            raw_renewable_prediction = dynamic_raw[:, :, 1:3] * out["renewable_ratio"]
            commitment, bounded_power, bounded_renewable, raw_power, raw_renewable, power_if_on = _postprocess_batch(
                calibrated_out, batch, device, gen_pmin, gen_pmax, commitment_thresholds.view(1, -1, 1))
            day_values.append(batch["day"].cpu().numpy().astype(np.int32))
            commitment_pred.append(commitment.cpu().numpy())
            commitment_prob.append(torch.sigmoid(out["status_logit"]).cpu().numpy())
            commitment_true.append(batch["status"].cpu().numpy())
            power_if_on_values.append(power_if_on.cpu().numpy())
            raw_inputs = batch["dynamic_raw"].cpu().numpy()
            load_input.append(raw_inputs[:, :, 0])
            wind_available_input.append(raw_inputs[:, :, 1])
            solar_available_input.append(raw_inputs[:, :, 2])
            power_pred.append(raw_power.cpu().numpy())
            power_post.append(bounded_power.cpu().numpy())
            power_true.append(batch["power_mw"].cpu().numpy())
            wind_pred.append(raw_wind_prediction.cpu().numpy())
            wind_calibrated_pred.append(calibrated_renewable_prediction[:, :, 0].cpu().numpy())
            wind_post.append(bounded_renewable[:, :, 0].cpu().numpy())
            wind_true.append(batch["wind_used_mw"].cpu().numpy())
            solar_pred.append(raw_renewable_prediction[:, :, 1].cpu().numpy())
            solar_calibrated_pred.append(calibrated_renewable_prediction[:, :, 1].cpu().numpy())
            solar_post.append(bounded_renewable[:, :, 1].cpu().numpy())
            solar_true.append(batch["solar_used_mw"].cpu().numpy())
            _sync_device(device)
            elapsed = time.perf_counter() - sample_start
            sample_seconds.extend([elapsed / dynamic.shape[0]] * dynamic.shape[0])

    days = np.concatenate(day_values)
    load_values = np.concatenate(load_input)
    wind_available_values = np.concatenate(wind_available_input)
    solar_available_values = np.concatenate(solar_available_input)
    p_raw = np.concatenate(power_pred); p_final = np.concatenate(power_post); p_true = np.concatenate(power_true)
    u_pred = np.concatenate(commitment_pred).astype(np.int8); u_prob = np.concatenate(commitment_prob)
    u_raw_pred = u_pred.copy()
    power_if_on = np.concatenate(power_if_on_values)
    u_true = np.concatenate(commitment_true).round().astype(np.int8)
    w_raw = np.concatenate(wind_pred); w_calibrated = np.concatenate(wind_calibrated_pred)
    w_final = np.concatenate(wind_post); w_true = np.concatenate(wind_true)
    s_raw = np.concatenate(solar_pred); s_calibrated = np.concatenate(solar_calibrated_pred)
    s_final = np.concatenate(solar_post); s_true = np.concatenate(solar_true)
    postprocess_start = time.perf_counter()
    repaired = []
    postprocess_sample_seconds = []
    checkpoint_mtime = int((output_dir / "best.pt").stat().st_mtime)
    calibration_tag = json.dumps(_calibration_metadata(renewable_calibration or {}),
                                 sort_keys=True, separators=(",", ":"))
    cache_variant = f"renewablecal_v3_{hashlib.sha1(calibration_tag.encode()).hexdigest()[:10]}"
    cache_dir = output_dir / f".test_repair_cache_{cache_variant}_{checkpoint_mtime}"
    cache_dir.mkdir(parents=True, exist_ok=True)
    progress_rows = []
    for i in range(len(days)):
        day = int(days[i])
        cache_path = cache_dir / f"day_{day:03d}.npz"
        sample_post_start = time.perf_counter()
        if cache_path.exists():
            with np.load(cache_path, allow_pickle=False) as cached:
                repaired_day = {key: cached[key] for key in cached.files}
            for key, value in repaired_day.items():
                if np.asarray(value).ndim == 0:
                    repaired_day[key] = np.asarray(value).item()
            elapsed = float(repaired_day.pop("_wall_time_s"))
        else:
            initial = _previous_day_boundary(day, boundary_labels, dispatch_constraints)
            repaired_day = repair_one_day(
                u_pred[i], p_raw[i], w_final[i], s_final[i], load_values[i],
                wind_available_values[i], solar_available_values[i],
                gen_pmin.detach().cpu().numpy(), gen_pmax.detach().cpu().numpy(), dispatch_constraints,
                **initial, debug=False)
            elapsed = time.perf_counter() - sample_post_start
            np.savez_compressed(cache_path, **repaired_day, _wall_time_s=elapsed)
        repaired.append(repaired_day)
        postprocess_sample_seconds.append(elapsed)
        progress_rows.append({
            "completed_samples": i + 1, "total_samples": len(days),
            "day_index_0based": day, "day_postprocessing_time_s": elapsed,
            "status": "complete",
        })
        pd.DataFrame(progress_rows).to_csv(
            output_dir / "test_postprocess_progress.csv", index=False, encoding="utf-8-sig")
        print(f"test post-processing day {i + 1}/{len(days)} (day_index_0based={day}) "
              f"time={elapsed:.2f}s", flush=True)
    u_dispatch = np.stack([row["commitment"] for row in repaired])
    p_final = np.stack([row["power_mw"] for row in repaired])
    p_balance = np.stack([row["stage1_power_mw"] for row in repaired])
    w_final = np.stack([row["wind_mw"] for row in repaired])
    s_final = np.stack([row["solar_mw"] for row in repaired])
    balance_residual = np.sum(p_final, axis=1) + w_final + s_final - load_values
    stage1_seconds = np.asarray([row["stage1_milp_time_s"] for row in repaired])
    ptdf_screen_seconds = np.asarray([row["ptdf_screen_time_s"] for row in repaired])
    stage2_lp_seconds = np.asarray([row["stage2_lp_time_s"] for row in repaired])
    stage2_seconds = np.asarray([row["stage2_milp_time_s"] for row in repaired])
    stage2_total_seconds = np.asarray([row["stage2_time_s"] for row in repaired])
    risk_before = np.asarray([row["risk_line_slots_before"] for row in repaired])
    risk_after = np.asarray([row["risk_line_slots_after"] for row in repaired])
    overload_after = np.asarray([row["line_overload_slots_after"] for row in repaired])
    risk_rounds = np.asarray([row["risk_repair_rounds"] for row in repaired])
    risk_targets = np.asarray([row["risk_target_ratio_used"] for row in repaired])
    max_line_loading = np.asarray([row["max_line_loading_ratio"] for row in repaired])
    postprocess_total = time.perf_counter() - postprocess_start
    neural_sample_seconds = list(sample_seconds)
    neural_inference_total = float(np.sum(neural_sample_seconds))
    end_to_end_sample_seconds = [neural_sample_seconds[i] + postprocess_sample_seconds[i]
                                 for i in range(len(days))]
    u_pred = u_dispatch
    end_to_end_total = float(np.sum(end_to_end_sample_seconds))

    metrics = pd.DataFrame([
        _metric_row("power_raw_mw", p_raw, p_true),
        _metric_row("power_postprocessed_mw", p_final, p_true),
        _metric_row("wind_raw_mw", w_raw, w_true),
        _metric_row("wind_calibrated_mw", w_calibrated, w_true),
        _metric_row("wind_postprocessed_mw", w_final, w_true),
        _metric_row("solar_raw_mw", s_raw, s_true),
        _masked_metric_row("solar_daylight_raw_mw", s_raw, s_true, solar_available_values > 1e-6),
        _metric_row("solar_calibrated_mw", s_calibrated, s_true),
        _metric_row("solar_postprocessed_mw", s_final, s_true),
        _masked_metric_row("solar_daylight_postprocessed_mw", s_final, s_true,
                            solar_available_values > 1e-6),
    ])
    u_flat, ut_flat = u_raw_pred.reshape(-1).astype(np.int8), u_true.reshape(-1)
    tp = int(np.sum((u_flat == 1) & (ut_flat == 1)))
    fp = int(np.sum((u_flat == 1) & (ut_flat == 0)))
    fn = int(np.sum((u_flat == 0) & (ut_flat == 1)))
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    commitment_bce = float(-np.mean(
        ut_flat * np.log(np.clip(u_prob.reshape(-1), 1e-7, 1.0 - 1e-7))
        + (1 - ut_flat) * np.log1p(-np.clip(u_prob.reshape(-1), 1e-7, 1.0 - 1e-7))
    ))
    metrics = pd.concat([metrics, pd.DataFrame([{
        "target": "commitment_model_01", "count": int(ut_flat.size),
        "bce": commitment_bce,
        "accuracy": float(np.mean(u_flat == ut_flat)),
        "precision": precision, "recall": recall,
        "f1": 2 * precision * recall / max(precision + recall, 1e-12),
    }, {
        "target": "commitment_dispatch_01", "count": int(ut_flat.size),
        "accuracy": float(np.mean(u_dispatch.reshape(-1) == ut_flat)),
        "precision": float(np.sum((u_dispatch.reshape(-1) == 1) & (ut_flat == 1)) /
                           max(np.sum(u_dispatch.reshape(-1) == 1), 1)),
        "recall": float(np.sum((u_dispatch.reshape(-1) == 1) & (ut_flat == 1)) /
                        max(np.sum(ut_flat == 1), 1)),
    }])], ignore_index=True)
    metrics.to_csv(output_dir / "test_metrics.csv", index=False, encoding="utf-8-sig")

    daily_metric_rows = []
    for i, day in enumerate(days):
        for name, pred, truth in (("power_postprocessed_mw", p_final[i], p_true[i]),
                                  ("wind_postprocessed_mw", w_final[i], w_true[i]),
                                  ("solar_postprocessed_mw", s_final[i], s_true[i])):
            error = np.asarray(pred, dtype=np.float64) - np.asarray(truth, dtype=np.float64)
            daily_metric_rows.append({
                "day_index_0based": int(day), "target": name,
                "count": int(error.size), "mae_mw": float(np.mean(np.abs(error))),
                "rmse_mw": float(np.sqrt(np.mean(error ** 2))),
            })
        daylight_mask = solar_available_values[i] > 1e-6
        daylight_error = np.asarray(s_final[i], dtype=np.float64)[daylight_mask] - np.asarray(
            s_true[i], dtype=np.float64)[daylight_mask]
        daily_metric_rows.append({
            "day_index_0based": int(day), "target": "solar_daylight_postprocessed_mw",
            "count": int(daylight_error.size),
            "mae_mw": float(np.mean(np.abs(daylight_error))) if daylight_error.size else float("nan"),
            "rmse_mw": float(np.sqrt(np.mean(daylight_error ** 2))) if daylight_error.size else float("nan"),
        })
    pd.DataFrame(daily_metric_rows).to_csv(
        output_dir / "test_daily_metrics.csv", index=False, encoding="utf-8-sig")

    slots = np.tile(np.arange(72, dtype=np.int32), len(days))
    day_column = np.repeat(days, 72)
    rows = pd.DataFrame({
        "day_index_0based": day_column,
        "slot_index_0based": slots,
        "interval_start": [f"{t // 3:02d}:{(t % 3) * 20:02d}" for t in slots],
        "load_total_mw": load_values.reshape(-1),
        "wind_available_mw": wind_available_values.reshape(-1),
        "wind_pred_raw_mw": w_raw.reshape(-1),
                        "wind_pred_calibrated_mw": w_calibrated.reshape(-1),
        "wind_pred_mw": w_final.reshape(-1),
        "wind_true_mw": w_true.reshape(-1),
        "solar_available_mw": solar_available_values.reshape(-1),
                        "solar_pred_raw_mw": s_raw.reshape(-1),
                        "solar_pred_calibrated_mw": s_calibrated.reshape(-1),
        "solar_pred_mw": s_final.reshape(-1), "solar_true_mw": s_true.reshape(-1),
        "net_load_mw": (load_values - w_final - s_final).reshape(-1),
        "predicted_generation_total_mw": p_final.sum(axis=1).reshape(-1),
        "power_balance_residual_mw": balance_residual.reshape(-1),
        "max_ptdf_line_loading_ratio": np.repeat(max_line_loading, 72),
        "risk_line_slots_before": np.repeat(risk_before, 72),
        "risk_line_slots_after": np.repeat(risk_after, 72),
        "line_overload_slots_after": np.repeat(overload_after, 72),
        "risk_repair_rounds": np.repeat(risk_rounds, 72),
        "risk_target_ratio_used": np.repeat(risk_targets, 72),
        "model_inference_time_s": np.repeat(neural_sample_seconds, 72),
        "stage1_milp_time_s": np.repeat(stage1_seconds, 72),
        "ptdf_screen_time_s": np.repeat(ptdf_screen_seconds, 72),
        "stage2_lp_time_s": np.repeat(stage2_lp_seconds, 72),
        "stage2_milp_time_s": np.repeat(stage2_seconds, 72),
        "stage2_time_s": np.repeat(stage2_total_seconds, 72),
        "postprocessing_wall_time_s": np.repeat(postprocess_sample_seconds, 72),
        "end_to_end_time_allocated_s": np.repeat(end_to_end_sample_seconds, 72),
    })
    p_raw_flat = p_raw.transpose(0, 2, 1).reshape(-1, p_raw.shape[1])
    p_pre_ptdf_flat = p_balance.transpose(0, 2, 1).reshape(-1, p_balance.shape[1])
    p_final_flat = p_final.transpose(0, 2, 1).reshape(-1, p_final.shape[1])
    p_true_flat = p_true.transpose(0, 2, 1).reshape(-1, p_true.shape[1])
    prediction_columns = {}
    for g in range(p_raw.shape[1]):
        prediction_columns[f"p_{g + 1:03d}_pred_raw_mw"] = p_raw_flat[:, g]
        prediction_columns[f"p_{g + 1:03d}_pred_balance_mw"] = p_pre_ptdf_flat[:, g]
        prediction_columns[f"p_{g + 1:03d}_pred_mw"] = p_final_flat[:, g]
        prediction_columns[f"p_{g + 1:03d}_true_mw"] = p_true_flat[:, g]
    u_raw_flat = u_raw_pred.transpose(0, 2, 1).reshape(-1, u_raw_pred.shape[1])
    u_pred_flat = u_pred.transpose(0, 2, 1).reshape(-1, u_pred.shape[1])
    u_prob_flat = u_prob.transpose(0, 2, 1).reshape(-1, u_prob.shape[1])
    u_true_flat = u_true.transpose(0, 2, 1).reshape(-1, u_true.shape[1])
    for g in range(u_pred.shape[1]):
        prediction_columns[f"u_{g + 1:03d}_pred_01"] = u_raw_flat[:, g]
        prediction_columns[f"u_{g + 1:03d}_dispatch_01"] = u_pred_flat[:, g]
        prediction_columns[f"u_{g + 1:03d}_prob"] = u_prob_flat[:, g]
        prediction_columns[f"u_{g + 1:03d}_true_01"] = u_true_flat[:, g]
    rows = pd.concat([rows, pd.DataFrame(prediction_columns)], axis=1)
    rows.to_csv(output_dir / "test_predictions.csv", index=False, encoding="utf-8-sig")

    sample_timing = pd.DataFrame({
        "day_index_0based": days,
        "model_inference_time_s": neural_sample_seconds,
        "stage1_milp_time_s": stage1_seconds,
        "ptdf_screen_time_s": ptdf_screen_seconds,
        "stage2_lp_time_s": stage2_lp_seconds,
        "stage2_milp_time_s": stage2_seconds,
        "stage2_time_s": stage2_total_seconds,
        "postprocessing_wall_time_s": postprocess_sample_seconds,
        "risk_line_slots_before": risk_before,
        "risk_line_slots_after": risk_after,
        "line_overload_slots_after": overload_after,
        "risk_repair_rounds": risk_rounds,
        "risk_target_ratio_used": risk_targets,
        "max_line_loading_ratio": max_line_loading,
        "end_to_end_time_allocated_s": end_to_end_sample_seconds,
    })

    timing_rows = [{
        "method": "neural_network_plus_all_postprocessing",
        "sample_count": int(len(days)),
        "total_time_s": neural_inference_total,
        "average_time_per_day_s": float(neural_inference_total / max(len(days), 1)),
        "stage1_milp_total_time_s": float(stage1_seconds.sum()),
        "ptdf_screen_total_time_s": float(ptdf_screen_seconds.sum()),
        "stage2_lp_total_time_s": float(stage2_lp_seconds.sum()),
        "stage2_milp_total_time_s": float(stage2_seconds.sum()),
        "stage2_total_time_s": float(stage2_total_seconds.sum()),
        "postprocessing_time_s": postprocess_total,
        "postprocessing_wall_time_s": float(np.sum(postprocess_sample_seconds)),
        "end_to_end_total_time_s": end_to_end_total,
        "end_to_end_average_time_per_day_s": float(end_to_end_total / max(len(days), 1)),
        "status": "complete",
    }]
    solver_time_path = project_dir / "outputs" / "gurobi" / "sample_solve_times.csv"
    if solver_time_path.exists():
        solver = pd.read_csv(solver_time_path)
        if {"day_index_0based", "gurobi_solve_time_s"}.issubset(solver.columns):
            test_solver = solver[solver["day_index_0based"].isin([int(d) for d in test_days])]
            if len(test_solver) == len(test_days):
                gurobi_total = float(test_solver["gurobi_solve_time_s"].sum())
                timing_rows.append({
                    "method": "gurobi_test_solve",
                    "sample_count": int(len(test_solver)),
                    "total_time_s": gurobi_total,
                    "average_time_per_day_s": float(gurobi_total / len(test_solver)),
                    "status": "complete",
                })
                timing_rows[0]["speedup_vs_gurobi"] = gurobi_total / max(end_to_end_total, 1e-9)
            else:
                timing_rows[0]["speedup_vs_gurobi"] = float("nan")
                timing_rows.append({"method": "gurobi_test_solve", "sample_count": int(len(test_solver)),
                                    "total_time_s": float("nan"), "average_time_per_day_s": float("nan"),
                                    "status": "incomplete_solver_times"})
    if len(timing_rows) > 1:
        solver = pd.read_csv(solver_time_path)
        test_solver = solver[solver["day_index_0based"].isin([int(d) for d in test_days])]
        solve_lookup = dict(zip(test_solver["day_index_0based"].astype(int), test_solver["gurobi_solve_time_s"]))
        sample_timing["gurobi_solve_time_s"] = sample_timing["day_index_0based"].map(solve_lookup)
    sample_timing.to_csv(output_dir / "test_sample_times.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(timing_rows).to_csv(output_dir / "test_timing.csv", index=False, encoding="utf-8-sig")
    metric_lookup = metrics.set_index("target")
    model_timing = timing_rows[0]
    solver_timing = next((row for row in timing_rows if row["method"] == "gurobi_test_solve"), {})
    summary = {
        "test_sample_count": int(len(days)),
        "commitment_bce": commitment_bce,
        "commitment_accuracy": float(metric_lookup.loc["commitment_model_01", "accuracy"]),
        "commitment_dispatch_accuracy": float(metric_lookup.loc["commitment_dispatch_01", "accuracy"]),
        "power_postprocessed_mae_mw": float(metric_lookup.loc["power_postprocessed_mw", "mae"]),
        "power_postprocessed_rmse_mw": float(metric_lookup.loc["power_postprocessed_mw", "rmse"]),
        "wind_postprocessed_mae_mw": float(metric_lookup.loc["wind_postprocessed_mw", "mae"]),
        "wind_postprocessed_rmse_mw": float(metric_lookup.loc["wind_postprocessed_mw", "rmse"]),
        "solar_postprocessed_mae_mw": float(metric_lookup.loc["solar_postprocessed_mw", "mae"]),
        "solar_postprocessed_rmse_mw": float(metric_lookup.loc["solar_postprocessed_mw", "rmse"]),
        "solar_daylight_postprocessed_mae_mw": float(
            metric_lookup.loc["solar_daylight_postprocessed_mw", "mae"]),
        "solar_daylight_postprocessed_rmse_mw": float(
            metric_lookup.loc["solar_daylight_postprocessed_mw", "rmse"]),
        "solar_daylight_availability_threshold_mw": 1e-6,
        "model_inference_total_time_s": float(model_timing["total_time_s"]),
        "model_inference_average_time_per_day_s": float(model_timing["average_time_per_day_s"]),
        "model_plus_postprocessing_total_time_s": float(model_timing["end_to_end_total_time_s"]),
        "model_plus_postprocessing_average_time_per_day_s": float(model_timing["end_to_end_average_time_per_day_s"]),
        "gurobi_test_total_time_s": float(solver_timing.get("total_time_s", float("nan"))),
        "gurobi_test_average_time_per_day_s": float(solver_timing.get("average_time_per_day_s", float("nan"))),
        "speedup_vs_gurobi_end_to_end": float(model_timing.get("speedup_vs_gurobi", float("nan"))),
    }
    pd.DataFrame([summary]).to_csv(output_dir / "test_summary.csv", index=False, encoding="utf-8-sig")
    import shutil
    shutil.rmtree(cache_dir, ignore_errors=True)
    return metrics, timing_rows


def evaluate_full_year_timing(model, dataset, edge_index, edge_attr, device, carbon_condition,
                              gen_pmin, gen_pmax, project_dir, output_dir,
                              commitment_thresholds, dispatch_constraints,
                              renewable_calibration=None):
    """Time one best-checkpoint inference per day over all 365 days.

    Training/validation/test optimization is excluded. This gives a full-year
    dispatch-inference time that can be compared with the 365 daily Gurobi solves.
    """
    import pandas as pd
    from torch.utils.data import DataLoader

    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
    model.eval()
    timing = []
    with torch.no_grad():
        for batch in loader:
            _sync_device(device)
            model_start = time.perf_counter()
            dynamic = batch["dynamic"].to(device)
            out = model(dynamic, batch["bus_static"].to(device), batch["gen_static"].to(device),
                        batch["gen_bus_index"][0].to(device), edge_index, edge_attr,
                        carbon_condition=torch.full((1,), float(carbon_condition), device=device),
                        gen_pmin=gen_pmin, gen_pmax=gen_pmax)
            out = _apply_renewable_calibration(
                out, batch["dynamic_raw"].to(device), renewable_calibration)
            commitment, bounded_power, renewable, raw_power, _, _ = _postprocess_batch(
                out, batch, device, gen_pmin, gen_pmax, commitment_thresholds.view(1, -1, 1))
            inputs = batch["dynamic_raw"].cpu().numpy()
            wind = renewable[:, :, 0].cpu().numpy()
            solar = renewable[:, :, 1].cpu().numpy()
            _sync_device(device)
            model_seconds = time.perf_counter() - model_start
            day = int(batch["day"].item())
            initial = _previous_day_boundary(day, dataset.labels, dispatch_constraints)
            post_start = time.perf_counter()
            repaired = repair_one_day(
                commitment[0].cpu().numpy(), bounded_power[0].cpu().numpy(), wind[0], solar[0],
                inputs[0, :, 0], inputs[0, :, 1], inputs[0, :, 2],
                gen_pmin.cpu().numpy(), gen_pmax.cpu().numpy(), dispatch_constraints, **initial)
            post_seconds = time.perf_counter() - post_start
            timing.append({
                "day_index_0based": day,
                "model_inference_time_s": model_seconds,
                "stage1_milp_time_s": repaired["stage1_milp_time_s"],
                "ptdf_screen_time_s": repaired["ptdf_screen_time_s"],
                "stage2_milp_time_s": repaired["stage2_milp_time_s"],
                "postprocessing_wall_time_s": post_seconds,
                "end_to_end_time_s": model_seconds + post_seconds,
                "risk_line_slots_before": repaired["risk_line_slots_before"],
                "risk_line_slots_after": repaired["risk_line_slots_after"],
                "line_overload_slots_after": repaired["line_overload_slots_after"],
                "risk_repair_rounds": repaired["risk_repair_rounds"],
                "risk_target_ratio_used": repaired["risk_target_ratio_used"],
                "max_line_loading_ratio": repaired["max_line_loading_ratio"],
            })
            pd.DataFrame(timing).to_csv(
                output_dir / "full_year_sample_times.csv", index=False, encoding="utf-8-sig")
            print(
                f"full-year timing day {len(timing)}/{len(dataset)} "
                f"(day_index_0based={day}) model={model_seconds:.2f}s "
                f"postprocess={post_seconds:.2f}s "
                f"overloads={repaired['line_overload_slots_after']}",
                flush=True,
            )

    daily = pd.DataFrame(timing).sort_values("day_index_0based")
    solver_path = project_dir / "outputs" / "gurobi" / "sample_solve_times.csv"
    solver = pd.read_csv(solver_path) if solver_path.exists() else pd.DataFrame()
    if {"day_index_0based", "gurobi_solve_time_s"}.issubset(solver.columns):
        daily = daily.merge(solver[["day_index_0based", "gurobi_solve_time_s"]],
                            on="day_index_0based", how="left", validate="one_to_one")
    daily.to_csv(output_dir / "full_year_sample_times.csv", index=False, encoding="utf-8-sig")

    model_total = float(daily["model_inference_time_s"].sum())
    end_to_end_total = float(daily["end_to_end_time_s"].sum())
    row = {
        "scope": "full_year_inference_plus_two_stage_postprocessing",
        "sample_count": int(len(daily)),
        "model_total_time_s": end_to_end_total,
        "neural_inference_total_time_s": model_total,
        "postprocessing_total_time_s": float(daily["postprocessing_wall_time_s"].sum()),
        "model_average_time_per_day_s": float(daily["model_inference_time_s"].mean()),
        "end_to_end_average_time_per_day_s": float(daily["end_to_end_time_s"].mean()),
        "status": "complete" if len(daily) == 365 else "incomplete_day_count",
        "training_time_included": False,
    }
    if "gurobi_solve_time_s" in daily:
        valid = daily["gurobi_solve_time_s"].notna()
        gurobi_total = float(daily.loc[valid, "gurobi_solve_time_s"].sum())
        row.update({
            "gurobi_sample_count": int(valid.sum()),
            "gurobi_total_time_s": gurobi_total if valid.all() else float("nan"),
            "gurobi_average_time_per_day_s": float(daily.loc[valid, "gurobi_solve_time_s"].mean()) if valid.any() else float("nan"),
            "speedup_vs_gurobi": gurobi_total / max(end_to_end_total, 1e-12) if valid.all() and len(daily) == 365 else float("nan"),
        })
    pd.DataFrame([row]).to_csv(output_dir / "full_year_timing_summary.csv", index=False, encoding="utf-8-sig")
    return row


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--device", default="auto")
    p.add_argument("--evaluate-only", action="store_true",
                   help="Evaluate the existing runs/best.pt without training again.")
    p.add_argument("--skip-full-year-timing", action="store_true",
                   help="Skip the optional 365-day timing pass after test evaluation.")
    p.add_argument("--validation-only", action="store_true",
                   help="Evaluate the saved checkpoint on validation data and stop before test data.")
    args = p.parse_args(); cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")); set_seed(cfg["seed"])
    final_refit = bool(cfg.get("final_refit", False))
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else ("cpu" if args.device == "auto" else args.device))
    tr = cfg["training"]; data_dir = Path(cfg["data_dir"]); label_path = Path(cfg.get("label_path", "outputs/gurobi/solver_labels.npz"))
    if not label_path.exists():
        raise FileNotFoundError(f"Missing Gurobi labels: {label_path}. Run run_gurobi.py first.")
    nodal_inputs = bool(cfg.get("model", {}).get("nodal_inputs", False))
    train_ds = ScenarioDataset(data_dir, None, *tr["train_days"], label_path=label_path,
                               include_injection_weights=nodal_inputs)
    val_ds = ScenarioDataset(data_dir, None, *tr["val_days"], fit_stats=train_ds.stats,
                             label_path=label_path, include_injection_weights=nodal_inputs)
    test_ds = ScenarioDataset(data_dir, None, *tr["test_days"], fit_stats=train_ds.stats,
                              label_path=label_path, include_injection_weights=nodal_inputs)
    full_year_ds = ScenarioDataset(data_dir, None, 0, 364, fit_stats=train_ds.stats,
                                   label_path=label_path, include_injection_weights=nodal_inputs)
    train_loader = DataLoader(train_ds, batch_size=tr["batch_size"], shuffle=True, num_workers=tr["num_workers"])
    val_loader = DataLoader(val_ds, batch_size=tr["batch_size"], shuffle=False, num_workers=tr["num_workers"])
    test_loader = DataLoader(test_ds, batch_size=tr["batch_size"], shuffle=False, num_workers=tr["num_workers"])
    timed_test_loader = DataLoader(test_ds, batch_size=1, shuffle=False, num_workers=tr["num_workers"])
    timed_val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=tr["num_workers"])
    edge_index, edge_attr = load_graph(data_dir.parent / "raw"); edge_index, edge_attr = edge_index.to(device), edge_attr.to(device)
    mcfg = cfg["model"]
    model = GATTCNTimeMixer(3, train_ds.bus_static.shape[1], train_ds.gen_static.shape[1], edge_attr.shape[1],
                            len(train_ds.gen), hidden_dim=mcfg["hidden_dim"], gat_layers=mcfg["gat_layers"],
                            gat_heads=mcfg["gat_heads"], tcn_window=mcfg["tcn_window"], scales=mcfg["temporal_scales"],
                            long_backbone=mcfg["long_backbone"], dropout=mcfg["dropout"],
                            nodal_inputs=nodal_inputs).to(device)
    initial_checkpoint = cfg.get("initial_checkpoint")
    if initial_checkpoint:
        initial = torch.load(initial_checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(initial["model"])
    gen_pmin = torch.as_tensor(train_ds.gen.pmin.to_numpy(dtype=np.float32), device=device)
    gen_pmax = torch.as_tensor(train_ds.gen.pmax.to_numpy(dtype=np.float32), device=device)
    renewable_loss_scales = tuple(
        max(float(np.mean(train_ds.x_raw[:, :, i])), 1.0) for i in (1, 2))
    selection_scales = {
        "power": max(float(np.mean(np.abs(train_ds.labels["power_mw"]))), 1.0),
        "wind": max(float(np.mean(np.abs(train_ds.labels["wind_used_mw"]))), 1.0),
        "solar": max(float(np.mean(np.abs(train_ds.labels["solar_used_mw"]))), 1.0),
    }
    checkpoint_metric = cfg.get("best_checkpoint_metric", "equal_weight_relative_mae")
    checkpoint_metric_keys = {
        "power_mae": ("power_mae_mw", "validation_projected_power_mae_mw"),
        "power_rmse": ("power_rmse_mw", "validation_projected_power_rmse_mw"),
        "wind_mae": ("wind_mae_mw", "validation_projected_wind_mae_mw"),
    }
    if checkpoint_metric != "equal_weight_relative_mae" and checkpoint_metric not in checkpoint_metric_keys:
        raise ValueError(f"Unsupported best_checkpoint_metric: {checkpoint_metric}")
    opt = torch.optim.AdamW(model.parameters(), lr=tr["learning_rate"], weight_decay=tr["weight_decay"])
    best_selection_score, wait = float("inf"), 0
    out_dir = Path(cfg.get("output_dir", "runs")); out_dir.mkdir(parents=True, exist_ok=True)
    dispatch_constraints = load_dispatch_constraints(data_dir.parent / "raw", train_ds.gen)
    postprocess_multipliers = cfg.get("postprocess_weight_multipliers", {})
    dispatch_constraints["metric_scales"] = {
        name: selection_scales[name] / max(float(postprocess_multipliers.get(name, 1.0)), 1e-6)
        for name in selection_scales
    }
    dispatch_constraints["preserve_renewable_predictions"] = cfg.get(
        "preserve_renewable_predictions", False)
    dispatch_constraints["dispatch_objective"] = cfg.get("dispatch_objective", "mae")
    for key in ("stage1_time_limit_s", "stage1_solution_limit", "stage1_mip_gap"):
        if key in cfg:
            dispatch_constraints[key] = cfg[key]
    history = []
    for epoch in range(1, 1 if args.evaluate_only else tr["epochs"] + 1):
        epoch_start = time.perf_counter()
        train_metrics = run_epoch(model, train_loader, edge_index, edge_attr, opt, device,
                                  cfg.get("carbon_condition_value", 0.0), gen_pmin, gen_pmax,
                                  renewable_loss_scales, loss_weights=cfg.get("loss", {}), train=True)
        if final_refit:
            epoch_time = time.perf_counter() - epoch_start
            history.append({"epoch": epoch, "epoch_time_s": epoch_time,
                            **{f"train_{key}_loss": value for key, value in train_metrics.items()}})
            torch.save({"model": model.state_dict(), "config": cfg,
                        "best_selection_metric": "fixed_epoch_final_refit_train_plus_validation",
                        "best_selection_score": float("nan"), "best_epoch": epoch},
                       out_dir / "best.pt")
            print(f"final-refit epoch={epoch:03d} train_loss={train_metrics['total']:.6f} "
                  f"status={train_metrics['status']:.6f} power={train_metrics['power']:.6f} "
                  f"wind={train_metrics['wind']:.6f} solar={train_metrics['solar']:.6f} "
                  f"time={epoch_time:.2f}s", flush=True)
            continue
        epoch_thresholds, _ = tune_commitment_thresholds(
            model, val_loader, edge_index, edge_attr, device,
            cfg.get("carbon_condition_value", 0.0), gen_pmin, gen_pmax, None)
        val_post_metrics = evaluate_postprocessed_metrics(
            model, val_loader, edge_index, edge_attr, device,
            cfg.get("carbon_condition_value", 0.0), gen_pmin, gen_pmax,
            dispatch_constraints, epoch_thresholds)
        if checkpoint_metric == "equal_weight_relative_mae":
            selection_score = float(np.mean([
                val_post_metrics["power_mae_mw"] / selection_scales["power"],
                val_post_metrics["wind_mae_mw"] / selection_scales["wind"],
                val_post_metrics["solar_mae_mw"] / selection_scales["solar"],
            ]))
            selection_name = "validation_projected_equal_weight_relative_mae_power_wind_solar"
        else:
            metric_key, selection_name = checkpoint_metric_keys[checkpoint_metric]
            selection_score = float(val_post_metrics[metric_key])
        epoch_time = time.perf_counter() - epoch_start
        history.append({
            "epoch": epoch, "epoch_time_s": epoch_time,
            **{f"train_{key}_loss": value for key, value in train_metrics.items()},
            **{f"val_projected_{key}": value for key, value in val_post_metrics.items()},
            "val_projected_equal_weight_relative_mae": selection_score,
            "val_checkpoint_selection_score": selection_score,
        })
        print(
            f"epoch={epoch:03d} train_loss={train_metrics['total']:.6f} "
            f"train_status_BCE={train_metrics['status']:.6f} "
            f"train_power_loss={train_metrics['power']:.6f} "
            f"train_wind_loss={train_metrics['wind']:.6f} "
            f"train_solar_loss={train_metrics['solar']:.6f} "
            f"train_balance_loss={train_metrics['balance']:.6f} "
            f"val_projected_MAE_MW(power/wind/solar)="
            f"{val_post_metrics['power_mae_mw']:.4f}/"
            f"{val_post_metrics['wind_mae_mw']:.4f}/"
            f"{val_post_metrics['solar_mae_mw']:.4f} "
            f"val_projected_RMSE_MW(power/wind/solar)="
            f"{val_post_metrics['power_rmse_mw']:.4f}/"
            f"{val_post_metrics['wind_rmse_mw']:.4f}/"
            f"{val_post_metrics['solar_rmse_mw']:.4f} "
            f"val_solar_daylight_MAE/RMSE_MW="
            f"{val_post_metrics['solar_daylight_mae_mw']:.4f}/"
            f"{val_post_metrics['solar_daylight_rmse_mw']:.4f} "
            f"val_total_relative_MAE(power+wind+solar)={selection_score:.6f} "
            f"time={epoch_time:.2f}s",
            flush=True,
        )
        if selection_score < best_selection_score:
            best_selection_score, wait = selection_score, 0
            torch.save({"model": model.state_dict(), "config": cfg,
                        "best_selection_metric": selection_name,
                        "validation_component_scales": selection_scales,
                        "best_selection_score": best_selection_score,
                        "best_epoch": epoch}, out_dir / "best.pt")
        else:
            wait += 1
            if wait >= tr["patience"]: break
    import pandas as pd
    if not args.evaluate_only:
        pd.DataFrame(history).to_csv(out_dir / "loss_history.csv", index=False, encoding="utf-8-sig")
    checkpoint = torch.load(out_dir / "best.pt", map_location=device, weights_only=False)
    best_selection_score = float(checkpoint.get("best_selection_score", float("nan")))
    model.load_state_dict(checkpoint["model"])
    calibration_loader = train_loader if (final_refit or args.validation_only) else val_loader
    renewable_calibration = fit_renewable_calibration(
        model, calibration_loader, edge_index, edge_attr, device,
        cfg.get("carbon_condition_value", 0.0), gen_pmin, gen_pmax)
    if cfg.get("solar_calibration_fit_train_val", False):
        train_calibration_loader = DataLoader(
            train_ds, batch_size=tr["batch_size"], shuffle=False,
            num_workers=tr["num_workers"])
        renewable_calibration["solar"] = fit_solar_calibrator_train_val(
            model, train_calibration_loader, val_loader, edge_index, edge_attr,
            device, cfg.get("carbon_condition_value", 0.0), gen_pmin, gen_pmax)
    renewable_calibration["fit_split"] = "training_plus_validation" if final_refit else "validation_only"
    (out_dir / "renewable_calibration.json").write_text(
        json.dumps(_calibration_metadata(renewable_calibration), indent=2), encoding="utf-8")
    for renewable_name, params in renewable_calibration.items():
        estimator = params.get("estimator") if isinstance(params, dict) else None
        if estimator is not None:
            import joblib
            joblib.dump(estimator, out_dir / f"{renewable_name}_calibrator.joblib")
    for name in ("wind", "solar"):
        raw_metrics = renewable_calibration[name]["cross_validated_raw"]
        cv_candidate = renewable_calibration[name]["cross_validated_candidate"]
        print(f"validation {name} forward-CV MAE="
              f"{raw_metrics['mae_mw']:.3f}->{cv_candidate['mae_mw']:.3f} MW; "
              f"method={renewable_calibration[name]['selected']}; "
              f"CV RMSE={cv_candidate['rmse_mw']:.3f} MW",
              flush=True)
    commitment_thresholds, val_commitment_accuracy = tune_commitment_thresholds(
        model, calibration_loader, edge_index, edge_attr, device,
        cfg.get("carbon_condition_value", 0.0), gen_pmin, gen_pmax, out_dir,
    )
    if args.validation_only:
        val_metrics = evaluate_postprocessed_metrics(
            model, val_loader, edge_index, edge_attr, device,
            cfg.get("carbon_condition_value", 0.0), gen_pmin, gen_pmax,
            dispatch_constraints, commitment_thresholds)
        validation_out = out_dir / "validation"
        validation_out.mkdir(parents=True, exist_ok=True)
        import shutil
        shutil.copy2(out_dir / "best.pt", validation_out / "best.pt")
        validation_table, validation_timing = evaluate_test_set(
            model, timed_val_loader, edge_index, edge_attr, device,
            cfg.get("carbon_condition_value", 0.0), gen_pmin, gen_pmax,
            Path.cwd(), list(range(tr["val_days"][0], tr["val_days"][1] + 1)),
            validation_out, commitment_thresholds, dispatch_constraints,
            full_year_ds.labels, renewable_calibration)
        validation_metrics = validation_table.set_index("target")
        val_solar = validation_metrics.loc["solar_daylight_postprocessed_mw"]
        val_timing = next(row for row in validation_timing if row["method"] ==
                          "neural_network_plus_all_postprocessing")
        val_metrics["solar_daylight_ptdf_mae_mw"] = float(val_solar["mae"])
        val_metrics["solar_daylight_ptdf_rmse_mw"] = float(val_solar["rmse"])
        val_metrics["nn_plus_postprocess_total_time_s"] = float(val_timing["end_to_end_total_time_s"])
        val_metrics["nn_plus_postprocess_average_time_per_day_s"] = float(
            val_timing["end_to_end_average_time_per_day_s"])
        (out_dir / "validation_postprocessed_metrics.json").write_text(
            json.dumps(val_metrics, indent=2), encoding="utf-8")
        print("Validation metrics after renewable calibration and PTDF post-processing:", flush=True)
        print(json.dumps(val_metrics, indent=2), flush=True)
        return
    metric_table, timing_rows = evaluate_test_set(
        model, timed_test_loader, edge_index, edge_attr, device,
        cfg.get("carbon_condition_value", 0.0), gen_pmin, gen_pmax, Path.cwd(),
        list(range(tr["test_days"][0], tr["test_days"][1] + 1)), out_dir,
        commitment_thresholds, dispatch_constraints, full_year_ds.labels,
        renewable_calibration,
    )
    full_year_timing = None
    if not args.evaluate_only and not args.skip_full_year_timing:
        full_year_timing = evaluate_full_year_timing(
            model, full_year_ds, edge_index, edge_attr, device,
            cfg.get("carbon_condition_value", 0.0), gen_pmin, gen_pmax, Path.cwd(), out_dir,
            commitment_thresholds, dispatch_constraints, renewable_calibration,
        )
    summary = {"best_selection_metric": checkpoint.get("best_selection_metric",
                                                       "validation_projected_equal_weight_relative_mae_power_wind_solar"),
               "final_refit_train_plus_validation": final_refit,
               "calibration_fit_split": "training_plus_validation" if final_refit else "validation_only",
               "best_selection_score": best_selection_score,
               "validation_component_scales_mw": selection_scales,
               "device": str(device), "label_path": str(label_path),
               "validation_commitment_accuracy_after_threshold_tuning": val_commitment_accuracy,
                "renewable_calibration": _calibration_metadata(renewable_calibration),
               "test_prediction_file": str(out_dir / "test_predictions.csv"),
               "test_metrics_are_postprocessed_physical_units": True,
               "test_metrics_file": str(out_dir / "test_metrics.csv"),
               "test_daily_metrics_file": str(out_dir / "test_daily_metrics.csv"),
               "test_timing_file": str(out_dir / "test_timing.csv"),
               "test_timing": timing_rows,
               "full_year_timing": full_year_timing,
               "full_year_sample_times_file": str(out_dir / "full_year_sample_times.csv"),
               "full_year_timing_summary_file": str(out_dir / "full_year_timing_summary.csv")}
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    post = metric_table.set_index("target")
    print("Final test metrics after dispatch post-processing (MW):", flush=True)
    for target in ("power_postprocessed_mw", "wind_postprocessed_mw", "solar_postprocessed_mw"):
        row = post.loc[target]
        print(f"  {target}: MAE={row['mae']:.6f}, RMSE={row['rmse']:.6f}", flush=True)
    daylight = post.loc["solar_daylight_postprocessed_mw"]
    print(f"  solar_daylight_postprocessed_mw: MAE={daylight['mae']:.6f}, "
          f"RMSE={daylight['rmse']:.6f}", flush=True)
    if full_year_timing is not None:
        print(
            f"full_year_inference samples={full_year_timing['sample_count']} "
            f"total={full_year_timing['model_total_time_s']:.3f}s "
            f"avg_per_day={full_year_timing['model_average_time_per_day_s']:.6f}s "
            f"speedup_vs_gurobi={full_year_timing.get('speedup_vs_gurobi', float('nan')):.3f}x",
            flush=True,
        )


if __name__ == "__main__": main()
