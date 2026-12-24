"""Training entry point for the GAN face-restoration pipeline.

Stages
------
  l1  : train the U-Net generator with L1 loss only (Adam, lr 2e-4, 20 epochs).
        Keep the checkpoint with the best validation PSNR, plus a 'last' one.
  gan : start from the best L1 generator, add a conditional PatchGAN discriminator
        with hinge adversarial loss. Generator loss = 1.0*L1 + 0.01*adv. Keep the
        checkpoint with the best validation LPIPS, plus the last one.

Required flags (per task)
-------------------------
  --resume        restore generator (and discriminator + both optimisers in the
                  GAN stage), epoch and best score from the 'last' checkpoint.
  --overfit 16    train on 16 fixed pairs (fixed damage, no flip) to prove the
                  model can memorise them.
  --benchmark     run 50 steps, print seconds/step and estimated time/epoch.
  --smoke         build a tiny fake dataset in a temp dir and run the whole
                  pipeline offline (prep + both stages + resume + eval). Never
                  touches the real data/checkpoints/outputs.

Checkpoints go in checkpoints/, logs+images in outputs/. All settings live in
config.yaml.

Losses (see run_step):
  * L1        : mean absolute error between restored and clean.
  * Hinge D   : E[relu(1 - D(real))] + E[relu(1 + D(fake))].
  * Hinge G   : -E[D(fake)]  (i.e. push fake scores up toward +1).
"""
from __future__ import annotations

import argparse
import copy
import shutil
import sys
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

# Make the repo root importable for `python train.py` and `python -m ...`.
REPO_ROOT = Path(__file__).resolve().parents[0]
sys.path.insert(0, str(REPO_ROOT))

from src.data import FaceDataset, get_loader  # noqa: E402
from src.metrics import get_lpips, psnr as _psnr  # noqa: E402
from src.models.discriminator import PatchDiscriminator  # noqa: E402
from src.models.unet import UNetGenerator  # noqa: E402
from src.prepare_data import find_image_dir, load_partition, prepare, sample_splits  # noqa: E402
from src.utils import (  # noqa: E402
    ensure_dir,
    get_device,
    load_config,
    quantize_8bit,
    read_names,
    save_grid,
    sync_device,
    write_csv,
)


# --------------------------------------------------------------------------- #
# Model / checkpoint helpers                                                   #
# --------------------------------------------------------------------------- #
def build_generator(cfg, device):
    m = cfg["model"]["unet"]
    return UNetGenerator(
        base_channels=int(m["base_channels"]),
        channel_multipliers=tuple(m["channel_multipliers"]),
        num_res_blocks=int(m["num_res_blocks"]),
        num_groups=int(m["num_groups"]),
        dropout=float(m.get("dropout", 0.0)),
    ).to(device)


def build_discriminator(cfg, device):
    m = cfg["model"]["discriminator"]
    return PatchDiscriminator(
        in_channels=int(m["in_channels"]),
        base_channels=int(m["base_channels"]),
        num_layers=int(m["num_layers"]),
        max_channels=int(m.get("max_channels", 512)),
    ).to(device)


def ckpt_dir(cfg):
    return Path(cfg["paths"]["checkpoints"])


def ckpt_path(stage, kind, tag=""):
    return ckpt_dir(cfg_global) / f"{tag}{stage}_{kind}.pt"


# cfg_global is set in main so ckpt_path can be called without threading cfg.
cfg_global = {}


def save_checkpoint(path, stage, G, D, opt_g, opt_d, epoch, best):
    ensure_dir(path.parent)
    payload = {
        "generator": G.state_dict(),
        "optimizer_g": opt_g.state_dict(),
        "epoch": epoch,
        "best": best,
    }
    if stage == "gan" and D is not None:
        payload["discriminator"] = D.state_dict()
        payload["optimizer_d"] = opt_d.state_dict()
    torch.save(payload, path)


def validation_metrics(loader, G, lpips_model, device, want_lpips):
    """Return (mean_psnr, mean_lpips_or_None) over the loader."""
    G.eval()
    psnrs, lps = [], []
    with torch.no_grad():
        for damaged, clean in loader:
            damaged = damaged.to(device)
            clean = clean.to(device)
            out = quantize_8bit(G.generate(damaged))
            psnrs.append(_psnr(out, clean))
            if want_lpips and lpips_model is not None:
                lps.append(lpips_model(out, clean))
    mean_psnr = float(torch.cat(psnrs).mean().item())
    mean_lp = float(torch.cat(lps).mean().item()) if lps else None
    return mean_psnr, mean_lp


def collect_fixed_pairs(split, cfg, n, mode="eval"):
    ds = FaceDataset(split, cfg, mode=mode)
    pairs = [ds[i] for i in range(min(n, len(ds)))]
    damaged = torch.stack([p[0] for p in pairs])
    clean = torch.stack([p[1] for p in pairs])
    return damaged, clean


# --------------------------------------------------------------------------- #
# One training step                                                            #
# --------------------------------------------------------------------------- #
def run_step(damaged, clean, G, D, opt_g, opt_d, cfg, stage, device):
    """Forward/backward for one batch. Returns a dict of scalar losses for logging."""
    damaged = damaged.to(device)
    clean = clean.to(device)

    opt_g.zero_grad()
    fake = G(damaged)
    l1 = F.l1_loss(fake, clean)

    if stage == "gan":
        # ---- Discriminator update (hinge) ----
        opt_d.zero_grad()
        real_logits = D(torch.cat([damaged, clean], dim=1))
        fake_logits = D(torch.cat([damaged, fake.detach()], dim=1))
        d_loss = (
            F.relu(1.0 - real_logits).mean()
            + F.relu(1.0 + fake_logits).mean()
        )
        d_loss.backward()
        opt_d.step()

        # ---- Generator update ----
        # Hinge generator objective: maximise D(fake) -> minimise -D(fake).
        fake_logits2 = D(torch.cat([damaged, fake], dim=1))
        adv = -fake_logits2.mean()
        g_loss = cfg["training"]["gan"]["lambda_l1"] * l1 + cfg["training"]["gan"]["lambda_adv"] * adv
    else:
        d_loss = None
        adv = None
        g_loss = l1

    g_loss.backward()
    opt_g.step()

    return {
        "g_loss": float(g_loss.item()),
        "l1": float(l1.item()),
        "d_loss": None if d_loss is None else float(d_loss.item()),
        "adv": None if adv is None else float(adv.item()),
    }


# --------------------------------------------------------------------------- #
# Benchmark                                                                     #
# --------------------------------------------------------------------------- #
def run_benchmark(train_loader, G, D, opt_g, opt_d, cfg, stage, device, n_steps, tag):
    G.train()
    if stage == "gan":
        D.train()
    it = iter(train_loader)
    # warm-up one step so CUDA/MPS caches are populated
    try:
        batch = next(it)
    except StopIteration:
        it = iter(train_loader)
        batch = next(it)
    run_step(batch[0], batch[1], G, D, opt_g, opt_d, cfg, stage, device)

    sync_device(device)
    t0 = time.perf_counter()
    for _ in range(n_steps):
        try:
            batch = next(it)
        except StopIteration:
            it = iter(train_loader)
            batch = next(it)
        run_step(batch[0], batch[1], G, D, opt_g, opt_d, cfg, stage, device)
    sync_device(device)
    dt = (time.perf_counter() - t0) / n_steps
    steps_per_epoch = max(1, len(train_loader))
    est = dt * steps_per_epoch
    print(
        f"[benchmark:{stage}{tag}] {dt:.4f}s/step ; "
        f"~{est:.2f}s per epoch over {steps_per_epoch} batches "
        f"(~{est/60:.2f} min/epoch)"
    )


# --------------------------------------------------------------------------- #
# Stage training                                                                #
# --------------------------------------------------------------------------- #
def train_stage(cfg, args, allow_stub=False):
    global cfg_global
    cfg_global.clear()
    cfg_global.update(cfg)

    device = get_device(cfg["training"]["device_order"])
    stage = args.stage
    is_gan = stage == "gan"

    # LPIPS is a required runtime dependency for every real training run. Load
    # it (and therefore verify the AlexNet weights) before any training step.
    # Smoke/tests explicitly pass allow_stub=True; the CLI never does.
    lpips_model = get_lpips(device, allow_stub=allow_stub)

    # --overfit writes to its own checkpoints so it never clobbers a real run.
    # --smoke already uses a temp directory, so no tag is needed there.
    tag = "overfit_" if args.overfit is not None else ""

    overfit = args.overfit
    epochs = int(cfg["training"][f"epochs_{stage}"])
    batch_size = int(cfg["training"]["batch_size"])
    num_workers = int(cfg["training"]["num_workers"])

    # ---- datasets / loaders ----
    if overfit is not None:
        train_loader = get_loader(
            "train", cfg, mode="train", epoch=0, overfit=overfit,
            batch_size=min(overfit, batch_size), num_workers=0, shuffle=True,
        )
        val_loader = get_loader(
            "val", cfg, mode="eval", epoch=0, overfit=overfit,
            batch_size=overfit, num_workers=0, shuffle=False,
        )
    else:
        train_loader = get_loader("train", cfg, mode="train", epoch=0,
                                  batch_size=batch_size, num_workers=num_workers)
        val_loader = get_loader("val", cfg, mode="eval", epoch=0,
                                batch_size=batch_size, num_workers=0, shuffle=False)

    # ---- models / optimisers ----
    G = build_generator(cfg, device)
    if is_gan:
        D = build_discriminator(cfg, device)
    else:
        D = None

    l1_cfg = cfg["training"]["l1"]
    gan_cfg = cfg["training"]["gan"]
    opt_g = torch.optim.Adam(
        G.parameters(), lr=float(l1_cfg["lr"] if not is_gan else gan_cfg["lr"]),
        betas=tuple(l1_cfg["betas"] if not is_gan else gan_cfg["betas"]),
        weight_decay=float(l1_cfg.get("weight_decay", 0.0) if not is_gan else gan_cfg.get("weight_decay", 0.0)),
    )
    if is_gan:
        opt_d = torch.optim.Adam(
            D.parameters(), lr=float(gan_cfg["lr"]), betas=tuple(gan_cfg["betas"]),
            weight_decay=float(gan_cfg.get("weight_decay", 0.0)),
        )
    else:
        opt_d = None

    # ---- resume / initialise ----
    start_epoch = 0
    best = -float("inf") if not is_gan else float("inf")  # PSNR higher better; LPIPS lower better

    if args.resume:
        path = ckpt_path(stage, "last", tag)
        if not path.exists():
            raise FileNotFoundError(f"No '{tag}{stage}_last' checkpoint at {path} to resume from.")
        ck = torch.load(path, map_location=device)
        G.load_state_dict(ck["generator"])
        opt_g.load_state_dict(ck["optimizer_g"])
        start_epoch = int(ck["epoch"]) + 1
        best = float(ck["best"])
        if is_gan and D is not None:
            D.load_state_dict(ck["discriminator"])
            opt_d.load_state_dict(ck["optimizer_d"])
        print(f"[train:{stage}] resumed from {path} at epoch {start_epoch}")
    elif is_gan:
        # Fresh GAN run must start from the best L1 generator, as specified.
        l1_best = ckpt_path("l1", "best", tag)
        if not l1_best.exists():
            raise FileNotFoundError(
                f"GAN stage requires the best L1 generator at {l1_best}. "
                "Run the L1 stage first, or use --resume with an existing GAN last checkpoint."
            )
        ck = torch.load(l1_best, map_location=device)
        G.load_state_dict(ck["generator"])
        print(f"[train:{stage}] initialised generator from L1 best: {l1_best}")

    best_kind = "LPIPS" if is_gan else "PSNR"

    # ---- benchmark only ----
    if args.benchmark:
        run_benchmark(train_loader, G, D, opt_g, opt_d, cfg, stage, device,
                      int(cfg["training"]["benchmark_steps"]), f" tag={tag}" if tag else "")
        return

    # ---- logging setup ----
    out_dir = Path(cfg["paths"]["outputs"])
    log_path = out_dir / cfg["paths"]["logs_subdir"] / f"train_{stage}{('_'+tag.rstrip('_')) if tag else ''}.csv"
    img_dir = out_dir / cfg["paths"]["images_subdir"]
    header = ["epoch", "step", "gen_loss", "l1_loss", "disc_loss", "val_psnr", "val_lpips"]

    print(f"[train:{stage}] device={device} epochs={epochs} batch={batch_size} overfit={overfit}")

    for epoch in range(start_epoch, epochs):
        train_loader.dataset.set_epoch(epoch)
        G.train()
        if is_gan:
            D.train()

        epoch_rows = []
        for step, (damaged, clean) in enumerate(train_loader):
            losses = run_step(damaged, clean, G, D, opt_g, opt_d, cfg, stage, device)

            # ---- NaN guard: stop with a clear error ----
            if np.isnan(losses["g_loss"]) or (
                losses["d_loss"] is not None and np.isnan(losses["d_loss"])
            ):
                raise RuntimeError(
                    f"NaN loss detected at epoch {epoch} step {step} "
                    f"(gen={losses['g_loss']}, disc={losses['d_loss']}). Stopping."
                )

            disc = "" if losses["d_loss"] is None else f"{losses['d_loss']:.6f}"
            epoch_rows.append([
                epoch, step, f"{losses['g_loss']:.6f}",
                f"{losses['l1']:.6f}", disc, "", "",
            ])
            if step % 50 == 0:
                print(f"  ep {epoch} step {step}: "
                      f"g={losses['g_loss']:.4f} l1={losses['l1']:.4f}"
                      + (f" d={losses['d_loss']:.4f}" if disc != "" else ""))

        # ---- validation ----
        mean_psnr, mean_lp = validation_metrics(
            val_loader, G, lpips_model, device, want_lpips=is_gan
        )
        if is_gan:
            improved = mean_lp < best
            best = mean_lp if improved else best
            val_str = f"val_psnr={mean_psnr:.2f} val_lpips={mean_lp:.4f}"
        else:
            improved = mean_psnr > best
            best = mean_psnr if improved else best
            val_str = f"val_psnr={mean_psnr:.2f}"

        # append val columns to last row of epoch
        if epoch_rows:
            epoch_rows[-1][5] = f"{mean_psnr:.4f}"
            epoch_rows[-1][6] = "" if mean_lp is None else f"{mean_lp:.4f}"
        write_csv(log_path, header, epoch_rows)
        print(f"  epoch {epoch}: {val_str}  best_{best_kind}={best:.4f}")

        # ---- save last (every epoch, both stages) + best ----
        save_checkpoint(ckpt_path(stage, "last", tag), stage, G, D, opt_g, opt_d, epoch, best)
        if improved:
            save_checkpoint(ckpt_path(stage, "best", tag), stage, G, D, opt_g, opt_d, epoch, best)

        # ---- fixed comparison grid (damaged | restored | clean) ----
        fixed_d, fixed_c = collect_fixed_pairs("val", cfg, int(cfg["eval"]["grid_examples"]), mode="eval")
        with torch.no_grad():
            fixed_r = quantize_8bit(G.generate(fixed_d.to(device))).cpu()
        grid = []
        for d, r, c in zip(fixed_d, fixed_r, fixed_c):
            grid += [d, r, c]
        grid_name = f"{tag}{stage}_epoch_{epoch:03d}.png" if tag else f"{stage}_epoch_{epoch:03d}.png"
        save_grid(img_dir / grid_name, grid, nrow=3)

    print(f"[train:{stage}] finished. Best {best_kind} = {best:.4f}")


# --------------------------------------------------------------------------- #
# Smoke test (offline, temporary)                                              #
# --------------------------------------------------------------------------- #
def run_smoke(base_cfg):
    """Build a tiny fake dataset in a temp dir and run the whole pipeline on CPU."""
    import random

    tmp = Path(tempfile.mkdtemp(prefix="face_restoration_smoke_"))
    print(f"[smoke] working in {tmp}")
    try:
        data_root = tmp / "data"
        img_dir = data_root / "img_align_celeba"
        img_dir.mkdir(parents=True)
        partition_path = data_root / "list_eval_partition.txt"
        processed_root = tmp / "processed"
        ckpt_root = tmp / "checkpoints"
        out_root = tmp / "outputs"

        counts = {"train": 40, "val": 16, "test": 16}
        split_map = {"train": 0, "val": 1, "test": 2}
        part_lines = []
        used = 0
        for split, n in counts.items():
            for _ in range(n):
                used += 1
                fn = f"{used:06d}.jpg"
                arr = np.random.randint(0, 256, (218, 178, 3), dtype=np.uint8)
                from PIL import Image

                Image.fromarray(arr).save(img_dir / fn)
                part_lines.append(f"{fn} {split_map[split]}")
        partition_path.write_text("\n".join(part_lines) + "\n")

        cfg = copy.deepcopy(base_cfg)
        cfg["data"]["root"] = str(data_root)
        cfg["data"]["partition_file"] = str(partition_path)
        cfg["data"]["processed_dir"] = str(processed_root)
        cfg["paths"]["checkpoints"] = str(ckpt_root)
        cfg["paths"]["outputs"] = str(out_root)
        cfg["training"]["num_workers"] = 0
        cfg["training"]["batch_size"] = 8
        cfg["training"]["device_order"] = ["cpu"]
        cfg["training"]["epochs_l1"] = 2
        cfg["training"]["epochs_gan"] = 2

        # preparation
        prepare(cfg, data_root, processed_root, split_sizes=counts)

        Args = argparse.Namespace

        # L1: train 2 epochs, then resume and train one more (tests resume + extra epoch).
        train_stage(cfg, Args(stage="l1", resume=False, overfit=None, benchmark=False, smoke=True), allow_stub=True)
        cfg["training"]["epochs_l1"] = int(cfg["training"]["epochs_l1"]) + 1
        train_stage(cfg, Args(stage="l1", resume=True, overfit=None, benchmark=False, smoke=True), allow_stub=True)

        # GAN: train 2 epochs, then resume and train one more.
        train_stage(cfg, Args(stage="gan", resume=False, overfit=None, benchmark=False, smoke=True), allow_stub=True)
        cfg["training"]["epochs_gan"] = int(cfg["training"]["epochs_gan"]) + 1
        train_stage(cfg, Args(stage="gan", resume=True, overfit=None, benchmark=False, smoke=True), allow_stub=True)

        # Evaluation (stub LPIPS so it runs offline)
        from evaluate import run_evaluate

        run_evaluate(cfg, allow_stub=True)

        # sanity: required artifacts exist
        required = [
            ckpt_root / "l1_last.pt", ckpt_root / "l1_best.pt",
            ckpt_root / "gan_last.pt", ckpt_root / "gan_best.pt",
            out_root / "eval" / "metrics.csv",
        ]
        missing = [str(p) for p in required if not p.exists()]
        if missing:
            raise RuntimeError(f"[smoke] missing expected outputs: {missing}")
        print("[smoke] PASSED - all stages, resume and evaluation ran on CPU.")
    except Exception as e:  # pragma: no cover
        print("[smoke] FAILED:")
        traceback.print_exc()
        raise
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# --------------------------------------------------------------------------- #
# CLI                                                                           #
# --------------------------------------------------------------------------- #
def parse_args():
    ap = argparse.ArgumentParser(description="Train the GAN face-restoration model.")
    ap.add_argument("--stage", choices=["l1", "gan"], default="l1")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--overfit", type=int, default=None)
    ap.add_argument("--benchmark", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--config", default=str(REPO_ROOT / "config.yaml"))
    return ap.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)

    if args.smoke:
        run_smoke(cfg)
        return

    try:
        train_stage(cfg, args, allow_stub=False)
    except FileNotFoundError as e:
        print(f"ERROR: {e}")
        print("Hint: prepare the dataset first with `python -m src.prepare_data` "
              "(or run `python train.py --smoke` for an offline test).")
        sys.exit(1)
    except RuntimeError as e:
        # Includes missing LPIPS weights and the explicit NaN guard.
        print(f"ERROR: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
