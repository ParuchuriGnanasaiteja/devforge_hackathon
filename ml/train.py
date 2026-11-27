"""Training pipeline for MonsoonResNet (CPU-optimized two-stage 1-step + multi-step rollout)."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from data_pipeline.dataset import MonsoonWindowDataset, date_to_doy_sincos
from data_pipeline.load_data import (
    DEFAULT_NC_PATH,
    chronological_split_indices,
    export_static_fields,
    load_climate_archive,
)
from data_pipeline.normalization import Normalizer
from evaluation.baselines import build_train_climatology
from evaluation.evaluate import evaluate_model
from ml.inference import COS_D, SIN_D, MonsoonPredictor, make_coord_grid
from ml.loss import MonsoonRolloutLoss
from ml.model import MonsoonPhysicsNet, MonsoonResNet, fit_fourier_climatology


def rollout_forward(
    model: torch.nn.Module,
    init_norm: torch.Tensor,     # [B, 3, 6, 32, 36]
    doy_sc: torch.Tensor,        # [B, 2]
    static_t: torch.Tensor,      # [1, 2, 32, 36]
    coord_t: torch.Tensor,       # [1, 2, 32, 36]
    horizon: int,
    tp_min_norm: float,
    t2m_min_norm: float,
    t2m_max_norm: float,
    tcwv_min_norm: float | None = None,
) -> torch.Tensor:
    """Differentiable autoregressive rollout for `horizon` steps -> [B, H, 6, 32, 36]."""
    b = init_norm.shape[0]
    st_b = static_t.expand(b, -1, -1, -1)
    co_b = coord_t.expand(b, -1, -1, -1)
    hist = init_norm
    s_v = doy_sc[:, 0]
    c_v = doy_sc[:, 1]
    preds = []

    for _ in range(horizon):
        d_cur = torch.stack([s_v, c_v], dim=-1)
        nxt = model(hist, st_b, d_cur, co_b)
        # Keep physical validity during differentiable rollout without inplace ops breaking autograd
        t2m_clamped = torch.clamp(nxt[:, 0:1], min=t2m_min_norm, max=t2m_max_norm)
        tp_clamped = torch.clamp(nxt[:, 1:2], min=tp_min_norm)
        if tcwv_min_norm is not None:
            tcwv_clamped = torch.clamp(nxt[:, 5:6], min=tcwv_min_norm)
            nxt_safe = torch.cat([t2m_clamped, tp_clamped, nxt[:, 2:5], tcwv_clamped], dim=1)
        else:
            nxt_safe = torch.cat([t2m_clamped, tp_clamped, nxt[:, 2:]], dim=1)
        preds.append(nxt_safe)
        hist = torch.cat([hist[:, 1:], nxt_safe.unsqueeze(1)], dim=1)
        s_next = s_v * COS_D + c_v * SIN_D
        c_next = c_v * COS_D - s_v * SIN_D
        s_v, c_v = s_next, c_next

    return torch.stack(preds, dim=1)


def train_stage(
    model: torch.nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    loss_fn: MonsoonRolloutLoss,
    static_t: torch.Tensor,
    coord_t: torch.Tensor,
    horizon: int,
    epochs: int,
    lr: float,
    tp_min_norm: float,
    t2m_min_norm: float,
    t2m_max_norm: float,
    stage_name: str,
    tcwv_min_norm: float | None = None,
    hist_shift_prob: float = 0.0,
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
        for init_norm, doy_sc, target_norm, _ in train_loader:
            optimizer.zero_grad(set_to_none=True)
            in_batch = init_norm
            if hist_shift_prob > 0.0:
                mask = torch.rand(init_norm.shape[0]) < hist_shift_prob
                if mask.any():
                    in_batch = init_norm.clone()
                    in_batch[mask, 0] = in_batch[mask, 2]
                    in_batch[mask, 1] = in_batch[mask, 2]
            pred_seq = rollout_forward(
                model, in_batch, doy_sc, static_t, coord_t, horizon,
                tp_min_norm, t2m_min_norm, t2m_max_norm, tcwv_min_norm=tcwv_min_norm,
            )
            loss = loss_fn(pred_seq, target_norm)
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
                pred_seq = rollout_forward(
                    model, init_norm, doy_sc, static_t, coord_t, horizon,
                    tp_min_norm, t2m_min_norm, t2m_max_norm, tcwv_min_norm=tcwv_min_norm,
                )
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
    ap.add_argument("--nc", default=str(DEFAULT_NC_PATH))
    ap.add_argument("--artifacts", default="artifacts")
    ap.add_argument("--reports", default="reports")
    ap.add_argument("--arch", default="physics_net", choices=["physics_net", "resnet"])
    ap.add_argument("--backbone", default="unet", choices=["unet", "resnet"])
    ap.add_argument("--log1p-tp", action="store_true", default=False)
    ap.add_argument("--hidden-dim", type=int, default=48)
    ap.add_argument("--num-blocks", type=int, default=4)
    ap.add_argument("--dilations", default="1,2,2,1")
    ap.add_argument("--mid-dilation", type=int, default=2)
    ap.add_argument("--epochs-s1", type=int, default=10)
    ap.add_argument("--epochs-s2", type=int, default=6)
    ap.add_argument("--epochs-s3", type=int, default=5)
    ap.add_argument("--rollout-horizon", type=int, default=8)
    ap.add_argument("--grad-weight", type=float, default=0.14)
    ap.add_argument("--var-weight", type=float, default=0.08)
    ap.add_argument("--var-min-ratio", type=float, default=0.65)
    ap.add_argument("--drift-weight", type=float, default=0.15)
    ap.add_argument("--csi-weight", type=float, default=0.06)
    ap.add_argument("--temp-diff-weight", type=float, default=0.04)
    ap.add_argument("--heavy-rain-boost", type=float, default=2.2)
    ap.add_argument("--hist-shift-prob", type=float, default=0.25)
    ap.add_argument("--s2-stride", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--model-name", default="MonsoonVerse-PhysicsUNet-v4")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    adir = Path(args.artifacts)
    adir.mkdir(parents=True, exist_ok=True)

    archive = load_climate_archive(args.nc)
    export_static_fields(archive, adir / "static_fields.npz")

    train_idx, val_idx = chronological_split_indices(archive.dates)
    train_phys, train_dates = archive.data[train_idx], archive.dates[train_idx]
    val_phys, val_dates = archive.data[val_idx], archive.dates[val_idx]

    build_train_climatology(train_phys, archive.dates_int[train_idx], out_path=adir / "climatology.npy")

    norm = Normalizer.fit(train_phys, archive.static, log1p_tp=args.log1p_tp)
    norm.save(adir / "norm_stats.json")

    train_norm = norm.normalize(train_phys)
    val_norm = norm.normalize(val_phys)
    static_norm = norm.normalize_static(archive.static)
    static_t = torch.from_numpy(static_norm[None])
    coord_t = torch.from_numpy(make_coord_grid()[None])

    tp_min_norm = float((0.0 - float(norm.mean[1])) / float(norm.std[1]))
    t2m_min_norm = float((233.15 - float(norm.mean[0])) / float(norm.std[0]))
    t2m_max_norm = float((333.15 - float(norm.mean[0])) / float(norm.std[0]))
    tcwv_min_norm = float((0.0 - float(norm.mean[5])) / float(norm.std[5]))

    dilations = [int(d) for d in args.dilations.split(",")]
    if args.arch == "physics_net":
        train_doy_sc = np.stack([date_to_doy_sincos(d) for d in train_dates]).astype(np.float32)
        clim_fourier = fit_fourier_climatology(train_norm, train_doy_sc, k_harm=4)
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
            "use_physics_features": True,
            "use_anom_decay": False,
            "mid_dilation": args.mid_dilation,
        }
        model: torch.nn.Module = MonsoonPhysicsNet(
            **{k: v for k, v in model_cfg.items() if k != "arch"},
            clim_fourier=clim_fourier,
        )
    else:
        model_cfg = {
            "t_in": 3,
            "n_dyn": 6,
            "n_static": 2,
            "n_time": 2,
            "n_coord": 2,
            "hidden_dim": args.hidden_dim,
            "num_blocks": len(dilations),
            "dilations": dilations,
        }
        model = MonsoonResNet(**model_cfg)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: {args.model_name} | params={n_params:,} | arch={args.arch} | cfg={model_cfg}")

    rain_thresh_val = float(np.log1p(10.0)) if args.log1p_tp else 10.0
    rain_thresh_norm = float((rain_thresh_val - float(norm.mean[1])) / float(norm.std[1]))
    loss_fn = MonsoonRolloutLoss(
        grad_weight=args.grad_weight,
        var_weight=args.var_weight,
        var_min_ratio=args.var_min_ratio,
        rain_thresh_norm=rain_thresh_norm,
        heavy_rain_boost=args.heavy_rain_boost,
        drift_weight=args.drift_weight,
        csi_weight=args.csi_weight,
        temp_diff_weight=args.temp_diff_weight,
    )

    # Stage 1: 1-step supervised warmup
    ds_tr1 = MonsoonWindowDataset(train_phys, train_norm, train_dates, horizon=1, stride=1)
    ds_va1 = MonsoonWindowDataset(val_phys, val_norm, val_dates, horizon=1, stride=1)
    dl_tr1 = DataLoader(ds_tr1, batch_size=args.batch_size, shuffle=True, drop_last=False)
    dl_va1 = DataLoader(ds_va1, batch_size=args.batch_size, shuffle=False)
    s1_res = train_stage(
        model, dl_tr1, dl_va1, loss_fn, static_t, coord_t,
        horizon=1, epochs=args.epochs_s1, lr=args.lr,
        tp_min_norm=tp_min_norm, t2m_min_norm=t2m_min_norm, t2m_max_norm=t2m_max_norm,
        tcwv_min_norm=tcwv_min_norm, stage_name="S1-1step",
    )

    # Stage 2: multi-step autoregressive fine-tuning
    s2_res = None
    if args.epochs_s2 > 0 and args.rollout_horizon > 1:
        ds_tr2 = MonsoonWindowDataset(train_phys, train_norm, train_dates, horizon=args.rollout_horizon, stride=args.s2_stride)
        ds_va2 = MonsoonWindowDataset(val_phys, val_norm, val_dates, horizon=args.rollout_horizon, stride=3)
        dl_tr2 = DataLoader(ds_tr2, batch_size=args.batch_size, shuffle=True, drop_last=False)
        dl_va2 = DataLoader(ds_va2, batch_size=args.batch_size, shuffle=False)
        s2_res = train_stage(
            model, dl_tr2, dl_va2, loss_fn, static_t, coord_t,
            horizon=args.rollout_horizon, epochs=args.epochs_s2, lr=args.lr * 0.35,
            tp_min_norm=tp_min_norm, t2m_min_norm=t2m_min_norm, t2m_max_norm=t2m_max_norm,
            tcwv_min_norm=tcwv_min_norm, stage_name=f"S2-{args.rollout_horizon}step",
        )

    # Stage 3: regime-shift & drift refinement
    s3_res = None
    if args.epochs_s3 > 0 and args.rollout_horizon > 1:
        loss_fn_s3 = MonsoonRolloutLoss(
            grad_weight=args.grad_weight,
            var_weight=args.var_weight,
            var_min_ratio=args.var_min_ratio,
            rain_thresh_norm=rain_thresh_norm,
            heavy_rain_boost=args.heavy_rain_boost,
            drift_weight=max(args.drift_weight, 0.22),
            csi_weight=args.csi_weight,
            temp_diff_weight=args.temp_diff_weight,
        )
        ds_tr3 = MonsoonWindowDataset(train_phys, train_norm, train_dates, horizon=args.rollout_horizon, stride=args.s2_stride)
        ds_va3 = MonsoonWindowDataset(val_phys, val_norm, val_dates, horizon=args.rollout_horizon, stride=3)
        s3_res = train_stage(
            model,
            DataLoader(ds_tr3, batch_size=args.batch_size, shuffle=True, drop_last=False),
            DataLoader(ds_va3, batch_size=args.batch_size, shuffle=False),
            loss_fn_s3, static_t, coord_t,
            horizon=args.rollout_horizon, epochs=args.epochs_s3, lr=6e-4 * 0.35,
            tp_min_norm=tp_min_norm, t2m_min_norm=t2m_min_norm, t2m_max_norm=t2m_max_norm,
            tcwv_min_norm=tcwv_min_norm, stage_name=f"S3-RegimeShift",
            hist_shift_prob=args.hist_shift_prob,
        )

    ckpt_path = adir / "model.pt"
    torch.save(
        {
            "model_name": args.model_name,
            "model_config": model_cfg,
            "state_dict": model.state_dict(),
        },
        ckpt_path,
    )

    meta = {
        "model_name": args.model_name,
        "params": n_params,
        "model_config": model_cfg,
        "cli_args": vars(args),
        "log1p_tp": args.log1p_tp,
        "grad_weight": args.grad_weight,
        "rollout_horizon_train": args.rollout_horizon,
        "stage1": s1_res,
        "stage2": s2_res,
        "stage3": s3_res,
    }
    (adir / "model_metadata.json").write_text(json.dumps(meta, indent=2))
    print(f"Saved checkpoint: {ckpt_path} ({ckpt_path.stat().st_size / 1024:.1f} KB)")

    # Run full validation evaluation immediately
    predictor = MonsoonPredictor(adir)
    stats_path = adir / "stats.json"
    if not stats_path.is_file():
        stats_path = DEFAULT_NC_PATH.parent.parent / "artifacts/stats.json"
    rep = evaluate_model(predictor, args.nc, stats_path, adir / "climatology.npy", args.reports, stride=14)
    print("VALIDATION SUMMARY:")
    print(json.dumps(rep["estimated_score_summary"], indent=2))


if __name__ == "__main__":
    main()
