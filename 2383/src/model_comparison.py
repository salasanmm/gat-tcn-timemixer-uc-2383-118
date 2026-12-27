from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.data.dataset import ScenarioDataset


MODEL_NAMES = ("mlp", "cnn1d", "lstm", "gcn_gru", "mamba_lite")


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_graph_features(project_dir: Path, bus_static: np.ndarray,
                        gen_bus_index: np.ndarray) -> np.ndarray:
    """Two-hop normalized graph features used by the ordinary GCN baseline."""
    raw = project_dir / "data" / "raw"
    bus = pd.read_csv(raw / "bus.csv")
    branch = pd.read_csv(raw / "branch.csv")
    n = len(bus)
    ids = {int(v): i for i, v in enumerate(bus.bus_i)}
    a = np.eye(n, dtype=np.float32)
    for row in branch.itertuples(index=False):
        i, j = ids.get(int(row.fbus)), ids.get(int(row.tbus))
        if i is None or j is None:
            continue
        a[i, j] = 1.0
        a[j, i] = 1.0
    deg = a.sum(1, keepdims=True)
    an = a / np.maximum(deg, 1.0)
    h1 = an @ bus_static
    h2 = an @ h1
    graph = np.concatenate([bus_static, h1, h2], axis=1)
    return graph[gen_bus_index].astype(np.float32)


class BaselineForecast(nn.Module):
    def __init__(self, name: str, gen_count: int, gen_dim: int, graph_gen: np.ndarray | None,
                 hidden: int = 64):
        super().__init__()
        self.name = name
        self.gen_count = gen_count
        self.gen_dim = gen_dim
        self.hidden = hidden
        self.graph_extra = graph_gen is not None
        if name == "mlp":
            self.temporal = nn.Sequential(nn.Linear(3, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU())
        elif name == "cnn1d":
            self.temporal = nn.Sequential(
                nn.Conv1d(3, hidden, 5, padding=2), nn.GELU(),
                nn.Conv1d(hidden, hidden, 5, padding=2), nn.GELU())
        elif name == "lstm":
            self.temporal = nn.LSTM(3, hidden, num_layers=1, batch_first=True)
        elif name == "gcn_gru":
            self.temporal = nn.GRU(3, hidden, num_layers=1, batch_first=True)
            self.gcn1 = nn.Linear(gen_dim * 3, hidden)
            self.gcn2 = nn.Linear(hidden, hidden)
        elif name == "mamba_lite":
            self.temporal_in = nn.Linear(3, hidden)
            self.temporal_conv = nn.Conv1d(hidden, hidden, 5, padding=4, groups=hidden)
            self.temporal_state = nn.GRU(hidden, hidden, num_layers=1, batch_first=True)
            self.temporal_gate = nn.Linear(hidden, hidden)
        else:
            raise ValueError(f"unknown model: {name}")
        static_dim = gen_dim if name != "gcn_gru" else hidden
        self.gen_embed = nn.Sequential(nn.Linear(static_dim, hidden), nn.GELU())
        self.fuse = nn.Sequential(nn.Linear(hidden * 2, hidden), nn.GELU(), nn.LayerNorm(hidden))
        self.status_head = nn.Linear(hidden, 1)
        self.power_head = nn.Linear(hidden, 1)
        self.renewable_head = nn.Sequential(nn.Linear(hidden, hidden // 2), nn.GELU(), nn.Linear(hidden // 2, 2))
        if graph_gen is not None:
            self.register_buffer("graph_gen", torch.as_tensor(graph_gen, dtype=torch.float32))
        else:
            self.graph_gen = None

    def encode_time(self, dynamic: torch.Tensor) -> torch.Tensor:
        if self.name == "mlp":
            return self.temporal(dynamic)
        if self.name == "cnn1d":
            return self.temporal(dynamic.transpose(1, 2)).transpose(1, 2)
        if self.name in ("lstm", "gcn_gru"):
            return self.temporal(dynamic)[0]
        z = self.temporal_in(dynamic)
        conv = self.temporal_conv(z.transpose(1, 2))[:, :, :dynamic.shape[1]].transpose(1, 2)
        state = self.temporal_state(conv)[0]
        return state * torch.sigmoid(self.temporal_gate(state))

    def forward(self, dynamic: torch.Tensor, gen_static: torch.Tensor,
                pmin: torch.Tensor, pmax: torch.Tensor):
        b, t, _ = dynamic.shape
        temporal = self.encode_time(dynamic)
        if self.name == "gcn_gru":
            graph = self.graph_gen.to(dynamic.device) if self.graph_gen is not None else gen_static
            graph = torch.tanh(self.gcn1(graph))
            graph = torch.tanh(self.gcn2(graph))
            gen_h = self.gen_embed(graph)
        else:
            gen_h = self.gen_embed(gen_static)
        temporal_gen = temporal[:, None, :, :].expand(-1, self.gen_count, -1, -1)
        gen_context = gen_h[None, :, None, :].expand(b, -1, t, -1)
        fused = self.fuse(torch.cat([temporal_gen, gen_context], dim=-1))
        status = self.status_head(fused).squeeze(-1)
        power_norm = torch.sigmoid(self.power_head(fused).squeeze(-1))
        renewable_ratio = torch.sigmoid(self.renewable_head(temporal))
        return {"status_logit": status, "power_norm": power_norm,
                "renewable_ratio": renewable_ratio}


def _forward(model, batch, device, pmin, pmax):
    dynamic = batch["dynamic"].to(device)
    gen_static = batch["gen_static"].to(device)
    if gen_static.dim() == 3:
        gen_static = gen_static[0]
    return model(dynamic, gen_static, pmin, pmax)


def loss_and_outputs(model, batch, device, pmin, pmax, loss_weights=None):
    out = _forward(model, batch, device, pmin, pmax)
    status_true = batch["status"].to(device)
    power_true = batch["power_mw"].to(device)
    wind_true = batch["wind_used_mw"].to(device)
    solar_true = batch["solar_used_mw"].to(device)
    avail = batch["dynamic_raw"].to(device)[:, :, 1:3]
    wind_pred, solar_pred = (avail * out["renewable_ratio"]).unbind(-1)
    pnorm_true = power_true / pmax.view(1, -1, 1).clamp_min(1.0)
    status_loss = nn.functional.binary_cross_entropy_with_logits(out["status_logit"], status_true)
    power_loss = nn.functional.huber_loss(out["power_norm"], pnorm_true)
    wind_scale = wind_true.abs().mean().clamp_min(1.0)
    solar_scale = solar_true.abs().mean().clamp_min(1.0)
    wind_loss = nn.functional.huber_loss(wind_pred / wind_scale, wind_true / wind_scale)
    solar_loss = nn.functional.huber_loss(solar_pred / solar_scale, solar_true / solar_scale)
    weights = loss_weights or {}
    balance_residual = out["power_norm"].mul(pmax.view(1, -1, 1)).sum(dim=1) + wind_pred + solar_pred - batch["dynamic_raw"].to(device)[:, :, 0]
    balance_scale = batch["dynamic_raw"].to(device)[:, :, 0].abs().mean(dim=1).clamp_min(1.0)
    balance_loss = (balance_residual.abs() / balance_scale[:, None]).mean()
    total = (float(weights.get("status_bce", 1.0)) * status_loss
             + float(weights.get("power_huber", 1.0)) * power_loss
             + float(weights.get("wind_huber", weights.get("renewable_huber", 1.0))) * wind_loss
             + float(weights.get("solar_huber", weights.get("renewable_huber", 1.0))) * solar_loss
             + float(weights.get("balance", 0.0)) * balance_loss)
    return total, out


def metric_values(pred, true):
    err = np.asarray(pred, dtype=np.float64) - np.asarray(true, dtype=np.float64)
    return float(np.mean(np.abs(err))), float(np.sqrt(np.mean(err * err)))


def evaluate(model, loader, device, pmin, pmax, loss_weights=None, inference_only=False):
    model.eval()
    all_power, all_power_true, all_wind, all_wind_true, all_solar, all_solar_true = [], [], [], [], [], []
    all_status, all_status_true, day_times = [], [], []
    test_loss_total = 0.0; test_count = 0
    with torch.no_grad():
        for batch in loader:
            _sync_device(device)
            start = time.perf_counter()
            out = _forward(model, batch, device, pmin, pmax)
            batch_loss, _ = loss_and_outputs(model, batch, device, pmin, pmax, loss_weights)
            test_loss_total += float(batch_loss) * batch["dynamic"].shape[0]
            test_count += batch["dynamic"].shape[0]
            dynamic_raw = batch["dynamic_raw"].to(device)
            avail = dynamic_raw[:, :, 1:3]
            renew = avail * out["renewable_ratio"]
            status_prob = torch.sigmoid(out["status_logit"])
            status = (status_prob >= 0.5).float()
            pmax3 = pmax.view(1, -1, 1)
            pmin3 = pmin.view(1, -1, 1)
            power = torch.where(status > 0, pmin3 + out["power_norm"] * (pmax3 - pmin3), torch.zeros_like(out["power_norm"]))
            _sync_device(device)
            elapsed = time.perf_counter() - start
            day_times.extend([elapsed / dynamic_raw.shape[0]] * dynamic_raw.shape[0])
            all_power.append(power.cpu().numpy()); all_power_true.append(batch["power_mw"].numpy())
            all_wind.append(renew[:, :, 0].cpu().numpy()); all_wind_true.append(batch["wind_used_mw"].numpy())
            all_solar.append(renew[:, :, 1].cpu().numpy()); all_solar_true.append(batch["solar_used_mw"].numpy())
            all_status.append(status.cpu().numpy()); all_status_true.append(batch["status"].numpy())
    p, pt = np.concatenate(all_power), np.concatenate(all_power_true)
    w, wt = np.concatenate(all_wind), np.concatenate(all_wind_true)
    s, st = np.concatenate(all_solar), np.concatenate(all_solar_true)
    u, ut = np.concatenate(all_status), np.concatenate(all_status_true)
    pmae, prmse = metric_values(p, pt); wmae, wrmse = metric_values(w, wt); smae, srmse = metric_values(s, st)
    pred_rows = []
    for i, day_time in enumerate(day_times):
        pred_rows.append({"sample_index": i, "inference_time_s": day_time,
                          "power_mae_mw": float(np.mean(np.abs(p[i]-pt[i]))),
                          "wind_mae_mw": float(np.mean(np.abs(w[i]-wt[i]))),
                          "solar_mae_mw": float(np.mean(np.abs(s[i]-st[i]))),
                          "commitment_accuracy": float(np.mean(u[i] == ut[i]))})
    return {
        "power_mae_mw": pmae, "power_rmse_mw": prmse,
        "wind_mae_mw": wmae, "wind_rmse_mw": wrmse,
        "solar_mae_mw": smae, "solar_rmse_mw": srmse,
        "commitment_accuracy": float(np.mean(u == ut)),
        "inference_total_time_s": float(np.sum(day_times)),
        "inference_average_time_per_day_s": float(np.mean(day_times)),
        "test_loss_same_objective": float(test_loss_total / max(test_count, 1)),
        "predictions": (p, pt, w, wt, s, st, u, ut),
        "sample_rows": pred_rows,
    }


def run_model(name, train_ds, val_ds, test_ds, project_dir, out_dir, device, epochs, batch_size, seed, loss_weights):
    seed_all(seed)
    gen_static_np = train_ds.gen_static
    graph_gen = load_graph_features(project_dir, train_ds.bus_static, train_ds.gen_bus_index) if name == "gcn_gru" else None
    model = BaselineForecast(name, len(train_ds.gen), gen_static_np.shape[1], graph_gen).to(device)
    pmin = torch.as_tensor(train_ds.gen.pmin.to_numpy(np.float32), device=device)
    pmax = torch.as_tensor(train_ds.gen.pmax.to_numpy(np.float32), device=device)
    tr_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    va_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    te_loader = DataLoader(test_ds, batch_size=1, shuffle=False, num_workers=0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
    model_dir = out_dir / name; model_dir.mkdir(parents=True, exist_ok=True)
    best = float("inf"); best_epoch = 0; wait = 0; logs = []
    train_start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train(); total = 0.0; count = 0; ep_start = time.perf_counter()
        for batch in tr_loader:
            loss, _ = loss_and_outputs(model, batch, device, pmin, pmax, loss_weights)
            optimizer.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); optimizer.step()
            total += float(loss.detach()) * batch["dynamic"].shape[0]; count += batch["dynamic"].shape[0]
        model.eval(); val_total = 0.0; val_count = 0
        with torch.no_grad():
            for batch in va_loader:
                loss, _ = loss_and_outputs(model, batch, device, pmin, pmax, loss_weights)
                val_total += float(loss) * batch["dynamic"].shape[0]; val_count += batch["dynamic"].shape[0]
        val_loss = val_total / max(val_count, 1); train_loss = total / max(count, 1)
        logs.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "epoch_time_s": time.perf_counter()-ep_start})
        if val_loss < best:
            best, best_epoch, wait = val_loss, epoch, 0
            torch.save({"model": model.state_dict(), "best_epoch": epoch, "val_loss": val_loss}, model_dir / "best.pt")
        else:
            wait += 1
            if wait >= 5: break
    checkpoint = torch.load(model_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    result = evaluate(model, te_loader, device, pmin, pmax, loss_weights)
    model_elapsed = time.perf_counter() - train_start
    metric = {k: v for k, v in result.items() if isinstance(v, (float, int))}
    metric.update({"model": name, "best_epoch": best_epoch, "training_total_time_s": model_elapsed,
                   "training_epochs_completed": len(logs)})
    pd.DataFrame(logs).to_csv(model_dir / "training_log.csv", index=False, encoding="utf-8-sig")
    p, pt, w, wt, s, st, u, ut = result.pop("predictions")
    rows = []
    for i, day in enumerate(test_ds.days):
        for t in range(p.shape[2]):
            rows.append({"day_index_0based": int(day), "slot_index_0based": t,
                         "power_pred_total_mw": float(p[i,:,t].sum()), "power_true_total_mw": float(pt[i,:,t].sum()),
                         "wind_pred_mw": float(w[i,t]), "wind_true_mw": float(wt[i,t]),
                         "solar_pred_mw": float(s[i,t]), "solar_true_mw": float(st[i,t]),
                         "commitment_accuracy": float(np.mean(u[i,:,t] == ut[i,:,t]))})
    pd.DataFrame(rows).to_csv(model_dir / "test_predictions.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(result.pop("sample_rows")).to_csv(model_dir / "test_sample_times.csv", index=False, encoding="utf-8-sig")
    (model_dir / "test_metrics.json").write_text(json.dumps(metric, indent=2), encoding="utf-8")
    return metric


def main():
    ap = argparse.ArgumentParser(description="Ordinary-model comparison for solver labels")
    ap.add_argument("--project-dir", default=".")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--models", nargs="+", default=list(MODEL_NAMES), choices=list(MODEL_NAMES))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    project = Path(args.project_dir).resolve(); seed_all(args.seed)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else ("cpu" if args.device == "auto" else args.device))
    data_dir = project / "data" / "processed"; label_path = project / "outputs" / "gurobi" / "solver_labels.npz"
    train_ds = ScenarioDataset(data_dir, None, 0, 254, label_path=label_path)
    val_ds = ScenarioDataset(data_dir, None, 255, 309, fit_stats=train_ds.stats, label_path=label_path)
    test_ds = ScenarioDataset(data_dir, None, 310, 364, fit_stats=train_ds.stats, label_path=label_path)
    out_dir = project / "output-model-comparison"; out_dir.mkdir(parents=True, exist_ok=True)
    # Match the loss actually implemented by the corresponding main project.
    if project.name == "118":
        loss_weights = {"status_bce": 1.0, "power_huber": 1.0, "wind_huber": 1.0, "solar_huber": 1.0, "balance": 0.0}
    else:
        loss_weights = {"status_bce": 1.0, "power_huber": 1.0, "wind_huber": 2.0, "solar_huber": 1.0, "balance": 1.0}
    rows = []
    for name in args.models:
        print(f"[{project.name}] training {name} on {device}", flush=True)
        rows.append(run_model(name, train_ds, val_ds, test_ds, project, out_dir, device, args.epochs, args.batch_size, args.seed, loss_weights))
        pd.DataFrame(rows).to_csv(out_dir / "comparison_summary.csv", index=False, encoding="utf-8-sig")
        print(rows[-1], flush=True)
    pd.DataFrame(rows).sort_values("power_mae_mw").to_csv(out_dir / "comparison_summary_by_power_mae.csv", index=False, encoding="utf-8-sig")
    readme = """# Ordinary model comparison\n\nFive ordinary baselines are trained with the same 255/55 day split and solver labels: MLP, 1D-CNN, LSTM, GCN-GRU, and dependency-free MambaLite. Metrics are calculated on the physical MW outputs after clipping commitment and generator limits. `inference_*` records neural inference only; it does not include the main model's PTDF/MILP post-processing.\n"""
    (out_dir / "README.md").write_text(readme, encoding="utf-8")
    print(f"comparison outputs: {out_dir}", flush=True)


if __name__ == "__main__":
    main()
