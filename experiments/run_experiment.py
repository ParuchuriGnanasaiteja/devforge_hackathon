"""Controlled experiment runner for MonsoonVerse-v4 candidates & ablations."""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data_pipeline.dataset import MonsoonWindowDataset, date_to_doy_sincos
from data_pipeline.load_data import chronological_split_indices, export_static_fields, load_climate_archive
from data_pipeline.normalization import Normalizer
from evaluation.baselines import build_train_climatology
from experiments.eval_suite import evaluate_artifacts
from ml.inference import COS_D, SIN_D, make_coord_grid
from ml.loss import MonsoonRolloutLoss
from ml.model import MonsoonPhysicsNet, MonsoonResNet, fit_fourier_climatology


def rollout_forward_v4(
    model: torch.nn.Module,
    init_norm: torch.Tensor,     # [B, 3, 6, 32, 36]
    doy_sc: torch.Tensor,        # [B, 2]
    static_t: torch.Tensor,      # [1, 2, 32, 36]
    coord_t: torch.Tensor,       # [1, 2, 32, 36]
    horizon: int,
    tp_min_norm: float,
    t2m_min_norm: float,
    t2m_max_norm: float,
    tcwv_min_norm: float,
) -> torch.Tensor:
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


def compute_random_patch_dyn_loss(
    model: torch.nn.Module,
    init_norm: torch.Tensor,
    doy_sc: torch.Tensor,
    pred_base: torch.Tensor,
    static_t: torch.Tensor,
    coord_t: torch.Tensor,
    bounds: tuple[float, float, float, float],
    rng: np.random.Generator,
    horizon: int = 6,
) -> torch.Tensor:
    """General physical advection/locality regularizer on random Gaussian patches (zero hardcoded boxes)."""
    b = min(16, init_norm.shape[0])
    h_use = min(horizon, pred_base.shape[1])
    sub_init = init_norm[:b].clone()
    sub_doy = doy_sc[:b]
    base_ref = pred_base[:b, :h_use].detach()

    ii = torch.arange(32, dtype=torch.float32).view(1, 1, 32, 1)
    jj = torch.arange(36, dtype=torch.float32).view(1, 1, 1, 36)
    pert = torch.zeros((b, 6, 32, 36), dtype=torch.float32)
    near_masks = torch.zeros((b, 32, 36), dtype=torch.bool)
    far_masks = torch.zeros((b, 32, 36), dtype=torch.bool)

    for k in range(b):
        cy = float(rng.uniform(4.0, 27.0))
        cx = float(rng.uniform(4.0, 31.0))
        rad = float(rng.uniform(2.5, 4.0))
        dist = torch.sqrt((ii[0, 0] - cy) ** 2 + (jj[0, 0] - cx) ** 2)
        gmask = torch.exp(-0.5 * (dist / rad) ** 2) * (dist <= rad + 1.5).float()
        near_masks[k] = dist <= (rad + 3.0)
        far_masks[k] = dist > (rad + 12.0)

        if rng.random() < 0.65:
            # General wind momentum anomaly (random sign/scale or proportional slowdown)
            scale = float(rng.uniform(-0.8, -0.3)) if rng.random() < 0.7 else float(rng.uniform(0.4, 0.9))
            pert[k, 2] = scale * sub_init[k, -1, 2] * gmask + float(rng.normal(0.0, 0.25)) * gmask
            pert[k, 3] = scale * sub_init[k, -1, 3] * gmask + float(rng.normal(0.0, 0.25)) * gmask
        else:
            # General thermal + moisture anomaly
            pert[k, 0] = float(rng.uniform(0.25, 0.75)) * gmask
            pert[k, 5] = float(rng.uniform(0.25, 0.75)) * gmask

    sub_init[:, -1] = sub_init[:, -1] + pert
    pred_pert = rollout_forward_v4(model, sub_init, sub_doy, static_t, coord_t, h_use, *bounds)
    diff = pred_pert - base_ref  # [b, h_use, 6, 32, 36]
    e = diff.pow(2).sum(dim=2)  # [b, h_use, 32, 36]
    e_in = pert.pow(2).sum(dim=1).sum(dim=(-2, -1)).clamp(min=1e-4)  # [b]

    # 1. Day-1 locality & no teleportation
    tot_d1 = e[:, 0].sum(dim=(-2, -1)).clamp(min=1e-6)
    out_d1 = (e[:, 0] * (~near_masks).float()).sum(dim=(-2, -1))
    far_any = (e * far_masks.unsqueeze(1).float()).sum(dim=(-2, -1)) / e.sum(dim=(-2, -1)).clamp(min=1e-6)
    loss_loc = F.relu(0.75 - (tot_d1 - out_d1) / tot_d1).mean() + F.relu(far_any - 0.02).mean()

    # 2. Advective persistence / outward propagation vs premature extinction
    peak_e = e.sum(dim=(-2, -1)).max(dim=1).values.clamp(min=1e-4)
    out_late = (e[:, h_use // 2 :] * (~near_masks).unsqueeze(1).float()).sum(dim=(-2, -1)).mean(dim=1)
    loss_prop = F.relu(0.035 - out_late / peak_e).mean() + F.relu((1.8 * out_d1 - out_late) / peak_e).mean()

    # 3. Energy stability (no blowup)
    loss_stab = F.relu(e.sum(dim=(-2, -1)).max(dim=1).values / e_in - 3.5).mean()
    return loss_loc + 2.0 * loss_prop + loss_stab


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
    dyn_reg_weight: float = 0.0,
    hist_shift_prob: float = 0.0,
    seed: int = 42,
) -> dict:
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1), eta_min=lr * 0.05)
    rng = np.random.default_rng(seed + horizon)

    best_val = float("inf")
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    history = []

    for ep in range(1, epochs + 1):
        t0 = time.perf_counter()
        model.train()
        tr_sum, tr_n = 0.0, 0
        for bi, (init_norm, doy_sc, target_norm, _) in enumerate(train_loader):
            optimizer.zero_grad(set_to_none=True)
            in_batch = init_norm
            if hist_shift_prob > 0.0:
                mask = torch.rand(init_norm.shape[0]) < hist_shift_prob
                if mask.any():
                    in_batch = init_norm.clone()
                    # Abrupt-regime robustness: occasionally align prior frames with latest step
                    in_batch[mask, 0] = in_batch[mask, 2]
                    in_batch[mask, 1] = in_batch[mask, 2]
            pred_seq = rollout_forward_v4(model, in_batch, doy_sc, static_t, coord_t, horizon, *bounds)
            loss = loss_fn(pred_seq, target_norm)
            if dyn_reg_weight > 0.0 and horizon >= 6 and (bi % 2 == 0):
                loss = loss + dyn_reg_weight * compute_random_patch_dyn_loss(
                    model, init_norm, doy_sc, pred_seq, static_t, coord_t, bounds, rng, horizon=6
                )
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
                pred_seq = rollout_forward_v4(model, init_norm, doy_sc, static_t, coord_t, horizon, *bounds)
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
    ap.add_argument("--nc", default="data/india_climate_train.nc")
    ap.add_argument("--backbone", default="unet", choices=["unet", "resnet"])
    ap.add_argument("--hidden-dim", type=int, default=48)
    ap.add_argument("--dilations", default="1,2,2,1")
    ap.add_argument("--use-anomaly-space", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--use-temporal-gate", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--use-physics-features", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--use-anom-decay", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--mid-dilation", type=int, default=2)
    ap.add_argument("--epochs-s1", type=int, default=10)
    ap.add_argument("--epochs-s2", type=int, default=6)
    ap.add_argument("--epochs-s3", type=int, default=0)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--grad-weight", type=float, default=0.14)
    ap.add_argument("--var-weight", type=float, default=0.08)
    ap.add_argument("--drift-weight", type=float, default=0.15)
    ap.add_argument("--csi-weight", type=float, default=0.12)
    ap.add_argument("--temp-diff-weight", type=float, default=0.08)
    ap.add_argument("--heavy-rain-boost", type=float, default=2.2)
    ap.add_argument("--dyn-reg-weight", type=float, default=0.0)
    ap.add_argument("--hist-shift-prob", type=float, default=0.0)
    ap.add_argument("--init-ckpt", default=None)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    exp_dir = REPO_ROOT / "experiments" / args.name
    adir = exp_dir / "artifacts"
    adir.mkdir(parents=True, exist_ok=True)

    archive = load_climate_archive(REPO_ROOT / args.nc)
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
        "use_anomaly_space": args.use_anomaly_space,
        "use_temporal_gate": args.use_temporal_gate,
        "use_physics_features": args.use_physics_features,
        "use_anom_decay": args.use_anom_decay,
        "mid_dilation": args.mid_dilation,
    }
    model = MonsoonPhysicsNet(**{k: v for k, v in model_cfg.items() if k != "arch"}, clim_fourier=clim_fourier)

    if args.init_ckpt:
        init_p = Path(args.init_ckpt)
        ckpt_in = torch.load(init_p, map_location="cpu", weights_only=True)
        model.load_state_dict(ckpt_in["state_dict"])
        print(f"Loaded warm-start checkpoint: {init_p}", flush=True)

    n_params = sum(p.numel() for p in model.parameters())
    model_name = f"MonsoonVerse-{args.name}"
    print(f"Experiment: {model_name} | params={n_params:,} | cfg={model_cfg}", flush=True)

    rain_thresh_norm = float((10.0 - float(norm.mean[1])) / float(norm.std[1]))
    loss_fn = MonsoonRolloutLoss(
        grad_weight=args.grad_weight,
        var_weight=args.var_weight,
        var_min_ratio=0.65,
        rain_thresh_norm=rain_thresh_norm,
        heavy_rain_boost=args.heavy_rain_boost,
        drift_weight=args.drift_weight,
        csi_weight=args.csi_weight,
        temp_diff_weight=args.temp_diff_weight,
    )

    t_start = time.perf_counter()
    s1_res = s2_res = s3_res = None

    if args.epochs_s1 > 0:
        ds_tr1 = MonsoonWindowDataset(train_phys, train_norm, train_dates, horizon=1, stride=1)
        ds_va1 = MonsoonWindowDataset(val_phys, val_norm, val_dates, horizon=1, stride=1)
        s1_res = run_stage(
            model,
            DataLoader(ds_tr1, batch_size=args.batch_size, shuffle=True),
            DataLoader(ds_va1, batch_size=args.batch_size, shuffle=False),
            loss_fn, static_t, coord_t, horizon=1, epochs=args.epochs_s1, lr=args.lr, bounds=bounds,
            stage_name=f"{args.name}/S1-1d", seed=args.seed,
        )

    if args.epochs_s2 > 0:
        ds_tr2 = MonsoonWindowDataset(train_phys, train_norm, train_dates, horizon=8, stride=3)
        ds_va2 = MonsoonWindowDataset(val_phys, val_norm, val_dates, horizon=8, stride=3)
        s2_res = run_stage(
            model,
            DataLoader(ds_tr2, batch_size=args.batch_size, shuffle=True),
            DataLoader(ds_va2, batch_size=args.batch_size, shuffle=False),
            loss_fn, static_t, coord_t, horizon=8, epochs=args.epochs_s2, lr=args.lr * 0.35, bounds=bounds,
            stage_name=f"{args.name}/S2-8d", dyn_reg_weight=args.dyn_reg_weight,
            hist_shift_prob=args.hist_shift_prob, seed=args.seed,
        )

    if args.epochs_s3 > 0:
        ds_tr3 = MonsoonWindowDataset(train_phys, train_norm, train_dates, horizon=14, stride=5)
        ds_va3 = MonsoonWindowDataset(val_phys, val_norm, val_dates, horizon=14, stride=5)
        s3_res = run_stage(
            model,
            DataLoader(ds_tr3, batch_size=args.batch_size, shuffle=True),
            DataLoader(ds_va3, batch_size=args.batch_size, shuffle=False),
            loss_fn, static_t, coord_t, horizon=14, epochs=args.epochs_s3, lr=args.lr * 0.15, bounds=bounds,
            stage_name=f"{args.name}/S3-14d", dyn_reg_weight=args.dyn_reg_weight, seed=args.seed,
        )

    total_train_sec = time.perf_counter() - t_start
    ckpt_path = adir / "model.pt"
    torch.save({"model_name": model_name, "model_config": model_cfg, "state_dict": model.state_dict()}, ckpt_path)

    meta = {
        "model_name": model_name,
        "params": n_params,
        "train_time_sec": round(total_train_sec, 2),
        "cli_args": vars(args),
        "model_config": model_cfg,
        "stage1": s1_res,
        "stage2": s2_res,
        "stage3": s3_res,
    }
    (adir / "model_metadata.json").write_text(json.dumps(meta, indent=2))
    (exp_dir / "train_history.json").write_text(json.dumps(meta, indent=2))

    # Immediately evaluate with <=4 CPU threads using unified harness
    rep = evaluate_artifacts(adir, nc_path=REPO_ROOT / args.nc, out_json=exp_dir / "eval_metrics.json")
    s13 = rep["official_score_summary_13shock"]
    c52 = rep["causality_52"]
    d14 = rep["extended_leads_14d"]["day_14"]
    print(
        f"\n>>> RESULT {model_name} ({total_train_sec:.1f}s train): "
        f"Score(13w)={s13['total_70']:.2f}/70 | D1={rep['extended_leads_14d']['day_1']['mean_ss_best']:+.4f} "
        f"| D4={rep['extended_leads_14d']['day_4']['mean_ss_best']:+.4f} "
        f"| D8={rep['extended_leads_14d']['day_8']['mean_ss_best']:+.4f} "
        f"| D14={d14['mean_ss_best']:+.4f} | warm52={c52['warm_ocean']['propagates_rate']:.1%} "
        f"| stall52={c52['monsoon_stall']['propagates_rate']:.1%} | lat10d={rep['latency_10d_ms']['mean']:.1f}ms",
        flush=True,
    )


if __name__ == "__main__":
    main()
