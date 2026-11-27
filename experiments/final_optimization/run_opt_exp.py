"""Controlled experiment runner for Final V4 Optimization Sprint (experiments/final_optimization/)."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data_pipeline.dataset import MonsoonWindowDataset, date_to_doy_sincos
from data_pipeline.load_data import chronological_split_indices, export_static_fields, load_climate_archive
from data_pipeline.normalization import Normalizer
from evaluation.baselines import build_train_climatology
from experiments.eval_suite import evaluate_artifacts
from ml.inference import COS_D, SIN_D, make_coord_grid
from ml.loss import MonsoonRolloutLoss
from ml.model import MonsoonPhysicsNet, fit_fourier_climatology

DEFAULT_OPT_NC = r"C:\Hackathons\climate-data\india_climate_train.nc"


def rollout_forward(
    model: torch.nn.Module,
    init_norm: torch.Tensor,
    doy_sc: torch.Tensor,
    static_t: torch.Tensor,
    coord_t: torch.Tensor,
    horizon: int,
    bounds: tuple[float, float, float, float],
) -> torch.Tensor:
    tp_min_norm, t2m_min_norm, t2m_max_norm, tcwv_min_norm = bounds
    b = init_norm.shape[0]
    st_b = static_t.expand(b, -1, -1, -1)
    co_b = coord_t.expand(b, -1, -1, -1)
    hist = init_norm
    s_v, c_v = doy_sc[:, 0], doy_sc[:, 1]
    preds = []
    for _ in range(horizon):
        d_cur = torch.stack([s_v, c_v], dim=-1)
        nxt = model(hist, st_b, d_cur, co_b)
        t2m_c = torch.clamp(nxt[:, 0:1], min=t2m_min_norm, max=t2m_max_norm)
        tp_c = torch.clamp(nxt[:, 1:2], min=tp_min_norm)
        tcwv_c = torch.clamp(nxt[:, 5:6], min=tcwv_min_norm)
        nxt_safe = torch.cat([t2m_c, tp_c, nxt[:, 2:5], tcwv_c], dim=1)
        preds.append(nxt_safe)
        hist = torch.cat([hist[:, 1:], nxt_safe.unsqueeze(1)], dim=1)
        s_v, c_v = s_v * COS_D + c_v * SIN_D, c_v * COS_D - s_v * SIN_D
    return torch.stack(preds, dim=1)


def make_horizon_weights(horizon: int, front_weight: float, decay_tau: float) -> list[float] | None:
    if front_weight <= 1.0 + 1e-6 or horizon <= 1:
        return None
    return [float(1.0 + (front_weight - 1.0) * math.exp(-k / max(decay_tau, 0.5))) for k in range(horizon)]


def run_stage(
    model: torch.nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    loss_fn: MonsoonRolloutLoss,
    static_t: torch.Tensor,
    coord_t: torch.Tensor,
    horizon: int,
    epochs: int,
    lr: float,
    bounds: tuple[float, float, float, float],
    stage_name: str,
    hist_shift_prob: float = 0.0,
    hist_lag_jitter: float = 0.0,
    anchor_s1_loader: DataLoader | None = None,
    anchor_s1_weight: float = 0.0,
) -> dict:
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1), eta_min=lr * 0.05)

    best_val = float("inf")
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    history = []

    for ep in range(1, epochs + 1):
        t0 = time.perf_counter()
        model.train()
        tr_sum, tr_n = 0.0, 0
        s1_iter = iter(anchor_s1_loader) if anchor_s1_loader is not None else None
        for init_norm, doy_sc, target_norm, _ in train_loader:
            optimizer.zero_grad(set_to_none=True)
            in_batch = init_norm
            if hist_shift_prob > 0.0 or hist_lag_jitter > 0.0:
                in_batch = init_norm.clone()
                if hist_shift_prob > 0.0:
                    mask = torch.rand(init_norm.shape[0]) < hist_shift_prob
                    if mask.any():
                        in_batch[mask, 0] = in_batch[mask, 2]
                        in_batch[mask, 1] = in_batch[mask, 2]
                if hist_lag_jitter > 0.0:
                    jmask = torch.rand(init_norm.shape[0]) < 0.30
                    if jmask.any():
                        in_batch[jmask, :2] = in_batch[jmask, :2] + hist_lag_jitter * torch.randn_like(in_batch[jmask, :2])
            pred_seq = rollout_forward(model, in_batch, doy_sc, static_t, coord_t, horizon, bounds)
            loss = loss_fn(pred_seq, target_norm)
            if s1_iter is not None and anchor_s1_weight > 0.0:
                try:
                    i1, d1, t1, _ = next(s1_iter)
                except StopIteration:
                    s1_iter = iter(anchor_s1_loader)
                    i1, d1, t1, _ = next(s1_iter)
                p1 = rollout_forward(model, i1, d1, static_t, coord_t, 1, bounds)
                loss = (1.0 - anchor_s1_weight) * loss + anchor_s1_weight * loss_fn(p1, t1)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            bs = init_norm.shape[0]
            tr_sum += float(loss.item()) * bs
            tr_n += bs
        scheduler.step()

        model.eval()
        va_sum, va_n = 0.0, 0
        with torch.no_grad():
            for init_norm, doy_sc, target_norm, _ in val_loader:
                pred_seq = rollout_forward(model, init_norm, doy_sc, static_t, coord_t, horizon, bounds)
                loss = loss_fn(pred_seq, target_norm)
                bs = init_norm.shape[0]
                va_sum += float(loss.item()) * bs
                va_n += bs

        tr_loss = tr_sum / max(tr_n, 1)
        va_loss = va_sum / max(va_n, 1)
        dt_s = time.perf_counter() - t0
        history.append({"epoch": ep, "train_loss": tr_loss, "val_loss": va_loss, "sec": round(dt_s, 2)})
        mark = "*" if va_loss < best_val else ""
        if va_loss < best_val:
            best_val = va_loss
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        print(f"[{stage_name}] ep {ep:02d}/{epochs} | train={tr_loss:.4f} | val={va_loss:.4f} | {dt_s:.1f}s {mark}", flush=True)

    model.load_state_dict(best_state)
    return {"best_val_loss": best_val, "history": history}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--nc", default=DEFAULT_OPT_NC)
    ap.add_argument("--backbone", default="unet", choices=["unet", "resnet"])
    ap.add_argument("--hidden-dim", type=int, default=48)
    ap.add_argument("--dilations", default="1,2,2,1")
    ap.add_argument("--mid-dilation", type=int, default=2)
    ap.add_argument("--physics-version", type=int, default=1)
    ap.add_argument("--use-physics-features", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--use-anom-decay", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--epochs-s1", type=int, default=10)
    ap.add_argument("--epochs-s2", type=int, default=6)
    ap.add_argument("--epochs-s3", type=int, default=5)
    ap.add_argument("--s2-horizon", type=int, default=8)
    ap.add_argument("--s3-horizon", type=int, default=8)
    ap.add_argument("--s2-stride", type=int, default=3)
    ap.add_argument("--s3-stride", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--s3-lr", type=float, default=2.1e-4)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--huber-beta", type=float, default=1.0)
    ap.add_argument("--channel-weights", default="1.0,1.4,1.0,1.0,1.0,1.0")
    ap.add_argument("--grad-weight", type=float, default=0.14)
    ap.add_argument("--var-weight", type=float, default=0.08)
    ap.add_argument("--drift-weight", type=float, default=0.15)
    ap.add_argument("--s3-drift-weight", type=float, default=0.22)
    ap.add_argument("--csi-weight", type=float, default=0.06)
    ap.add_argument("--temp-diff-weight", type=float, default=0.04)
    ap.add_argument("--heavy-rain-boost", type=float, default=2.2)
    ap.add_argument("--front-weight", type=float, default=1.0)
    ap.add_argument("--front-tau", type=float, default=3.5)
    ap.add_argument("--hist-shift-prob", type=float, default=0.25)
    ap.add_argument("--hist-lag-jitter", type=float, default=0.0)
    ap.add_argument("--anchor-s1-weight", type=float, default=0.0)
    ap.add_argument("--init-ckpt", default=None)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    exp_dir = REPO_ROOT / "experiments/final_optimization" / args.name
    adir = exp_dir / "artifacts"
    adir.mkdir(parents=True, exist_ok=True)
    (exp_dir / "config.json").write_text(json.dumps(vars(args), indent=2))

    archive = load_climate_archive(args.nc)
    export_static_fields(archive, adir / "static_fields.npz")
    shutil.copy2(REPO_ROOT / "artifacts/stats.json", adir / "stats.json")

    train_idx, val_idx = chronological_split_indices(archive.dates)
    train_phys, train_dates = archive.data[train_idx], archive.dates[train_idx]
    val_phys, val_dates = archive.data[val_idx], archive.dates[val_idx]

    build_train_climatology(train_phys, archive.dates_int[train_idx], out_path=adir / "climatology.npy")
    norm = Normalizer.fit(train_phys, archive.static, log1p_tp=False)
    norm.save(adir / "norm_stats.json")

    train_norm = norm.normalize(train_phys)
    val_norm = norm.normalize(val_phys)
    static_norm = norm.normalize_static(archive.static)
    static_t = torch.from_numpy(static_norm[None])
    coord_t = torch.from_numpy(make_coord_grid()[None])

    bounds = (
        float((0.0 - float(norm.mean[1])) / float(norm.std[1])),
        float((233.15 - float(norm.mean[0])) / float(norm.std[0])),
        float((333.15 - float(norm.mean[0])) / float(norm.std[0])),
        float((0.0 - float(norm.mean[5])) / float(norm.std[5])),
    )

    train_doy_sc = np.stack([date_to_doy_sincos(d) for d in train_dates]).astype(np.float32)
    clim_fourier = fit_fourier_climatology(train_norm, train_doy_sc, k_harm=4)
    phys_offsets = (norm.mean / norm.std).astype(np.float32) if (args.physics_version >= 2 and args.use_physics_features) else None

    dilations = [int(d) for d in args.dilations.split(",")]
    model_cfg = {
        "arch": "physics_net",
        "t_in": 3,
        "n_dyn": 6,
        "n_static": 2,
        "n_time": 2,
        "n_coord": 2,
        "hidden_dim": args.hidden_dim,
        "dilations": dilations,
        "k_harm": 4,
        "backbone": args.backbone,
        "use_anomaly_space": True,
        "use_temporal_gate": True,
        "use_physics_features": args.use_physics_features,
        "use_anom_decay": args.use_anom_decay,
        "mid_dilation": args.mid_dilation,
        "physics_version": args.physics_version,
    }
    model = MonsoonPhysicsNet(
        **{k: v for k, v in model_cfg.items() if k != "arch"},
        clim_fourier=clim_fourier,
        phys_offsets=phys_offsets,
    )

    if args.init_ckpt:
        ckpt_in = torch.load(args.init_ckpt, map_location="cpu", weights_only=True)
        model.load_state_dict(ckpt_in["state_dict"])
        print(f"Loaded warm-start checkpoint: {args.init_ckpt}", flush=True)

    n_params = sum(p.numel() for p in model.parameters())
    model_name = f"MonsoonVerse-{args.name}"
    print(f"Experiment: {model_name} | params={n_params:,} | cfg={model_cfg}", flush=True)

    rain_thresh_norm = float((10.0 - float(norm.mean[1])) / float(norm.std[1]))
    hw_s2 = make_horizon_weights(args.s2_horizon, args.front_weight, args.front_tau)
    hw_s3 = make_horizon_weights(args.s3_horizon, args.front_weight, args.front_tau)
    ch_w = [float(x) for x in args.channel_weights.split(",")]

    loss_s12 = MonsoonRolloutLoss(
        channel_weights=ch_w,
        grad_weight=args.grad_weight,
        var_weight=args.var_weight,
        var_min_ratio=0.65,
        rain_thresh_norm=rain_thresh_norm,
        heavy_rain_boost=args.heavy_rain_boost,
        huber_beta=args.huber_beta,
        drift_weight=args.drift_weight,
        csi_weight=args.csi_weight,
        temp_diff_weight=args.temp_diff_weight,
        horizon_weights=hw_s2,
    )
    loss_s3 = MonsoonRolloutLoss(
        channel_weights=ch_w,
        grad_weight=args.grad_weight,
        var_weight=args.var_weight,
        var_min_ratio=0.65,
        rain_thresh_norm=rain_thresh_norm,
        heavy_rain_boost=args.heavy_rain_boost,
        huber_beta=args.huber_beta,
        drift_weight=args.s3_drift_weight,
        csi_weight=args.csi_weight,
        temp_diff_weight=args.temp_diff_weight,
        horizon_weights=hw_s3,
    )

    t0_all = time.perf_counter()
    s1_res = s2_res = s3_res = None

    ds_tr1 = MonsoonWindowDataset(train_phys, train_norm, train_dates, horizon=1, stride=1)
    ds_va1 = MonsoonWindowDataset(val_phys, val_norm, val_dates, horizon=1, stride=1)
    dl_tr1 = DataLoader(ds_tr1, batch_size=args.batch_size, shuffle=True)

    if args.epochs_s1 > 0:
        s1_res = run_stage(
            model, dl_tr1, DataLoader(ds_va1, batch_size=args.batch_size, shuffle=False),
            loss_s12, static_t, coord_t, horizon=1, epochs=args.epochs_s1, lr=args.lr, bounds=bounds,
            stage_name=f"{args.name}/S1-1d",
        )

    if args.epochs_s2 > 0:
        ds_tr2 = MonsoonWindowDataset(train_phys, train_norm, train_dates, horizon=args.s2_horizon, stride=args.s2_stride)
        ds_va2 = MonsoonWindowDataset(val_phys, val_norm, val_dates, horizon=args.s2_horizon, stride=3)
        s2_res = run_stage(
            model, DataLoader(ds_tr2, batch_size=args.batch_size, shuffle=True),
            DataLoader(ds_va2, batch_size=args.batch_size, shuffle=False),
            loss_s12, static_t, coord_t, horizon=args.s2_horizon, epochs=args.epochs_s2, lr=args.lr * 0.35, bounds=bounds,
            stage_name=f"{args.name}/S2-{args.s2_horizon}d",
        )

    if args.epochs_s3 > 0:
        ds_tr3 = MonsoonWindowDataset(train_phys, train_norm, train_dates, horizon=args.s3_horizon, stride=args.s3_stride)
        ds_va3 = MonsoonWindowDataset(val_phys, val_norm, val_dates, horizon=args.s3_horizon, stride=3)
        s3_res = run_stage(
            model, DataLoader(ds_tr3, batch_size=args.batch_size, shuffle=True),
            DataLoader(ds_va3, batch_size=args.batch_size, shuffle=False),
            loss_s3, static_t, coord_t, horizon=args.s3_horizon, epochs=args.epochs_s3, lr=args.s3_lr, bounds=bounds,
            stage_name=f"{args.name}/S3-{args.s3_horizon}d",
            hist_shift_prob=args.hist_shift_prob,
            hist_lag_jitter=args.hist_lag_jitter,
            anchor_s1_loader=dl_tr1 if args.anchor_s1_weight > 0.0 else None,
            anchor_s1_weight=args.anchor_s1_weight,
        )

    total_train_sec = time.perf_counter() - t0_all
    ckpt_path = adir / "model.pt"
    torch.save({"model_name": model_name, "model_config": model_cfg, "state_dict": model.state_dict()}, ckpt_path)
    ckpt_sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()

    meta = {
        "model_name": model_name,
        "params": n_params,
        "ckpt_sha256": ckpt_sha,
        "train_time_sec": round(total_train_sec, 2),
        "cli_args": vars(args),
        "model_config": model_cfg,
        "stage1": s1_res,
        "stage2": s2_res,
        "stage3": s3_res,
    }
    (adir / "model_metadata.json").write_text(json.dumps(meta, indent=2))
    (exp_dir / "train_history.json").write_text(json.dumps(meta, indent=2))

    rep = evaluate_artifacts(adir, nc_path=Path(args.nc), out_json=exp_dir / "eval_metrics.json")
    s13 = rep["official_score_summary_13shock"]
    s52 = rep["official_score_summary_52shock"]
    c13 = rep["causality_13"]
    c52 = rep["causality_52"]
    e14 = rep["extended_leads_14d"]
    print(
        f"\n>>> RESULT {model_name} ({total_train_sec:.1f}s): Score13={s13['total_70']:.2f}/70 Score52={s52['total_70']:.2f}/70 | "
        f"RMSE={s13['forecast_rmse_pts_30']:.2f} CSI={s13['forecast_csi_pts_15']:.2f} Blur={s13['anti_blur_pts_10']:.2f} Caus13={s13['causality_pts_15']:.2f} | "
        f"D1={e14['day_1']['mean_ss_best']:+.4f} D4={e14['day_4']['mean_ss_best']:+.4f} D8={e14['day_8']['mean_ss_best']:+.4f} "
        f"D10={e14['day_10']['mean_ss_best']:+.4f} D14={e14['day_14']['mean_ss_best']:+.4f} | "
        f"warm13={c13['warm_ocean']['propagates_rate']:.1%} warm52={c52['warm_ocean']['propagates_rate']:.1%} "
        f"stall13={c13['monsoon_stall']['propagates_rate']:.1%} stall52={c52['monsoon_stall']['propagates_rate']:.1%} | "
        f"lat10d={rep['latency_10d_ms']['mean']:.2f}ms valid={rep['validity_all_pass']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
