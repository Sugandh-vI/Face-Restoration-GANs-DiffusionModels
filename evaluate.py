"""Evaluate the restoration models on the 5,000 test pairs.

Compares three methods:
  * Damaged input  (baseline)
  * L1 U-Net       (generator from the best L1 checkpoint)
  * GAN            (generator from the best GAN checkpoint)

Metrics: PSNR, SSIM (both on 8-bit-quantised outputs), LPIPS (AlexNet, [-1,1]).
We also measure per-image inference time at batch size 1 (device synced).

Outputs (under outputs/eval/):
  * metrics.csv        - per-image numbers
  * metrics.md         - summary markdown table
  * example_grid.png   - damaged | L1 | GAN | clean for a few fixed images
  * worst_grid.png     - worst cases by GAN LPIPS (damaged | GAN | clean)

Run with:  python evaluate.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import time

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[0]
sys.path.insert(0, str(REPO_ROOT))

from src.data import FaceDataset, get_loader  # noqa: E402
from src.metrics import get_lpips, psnr as _psnr, ssim as _ssim  # noqa: E402
from src.models.unet import UNetGenerator  # noqa: E402
from src.utils import (  # noqa: E402
    get_device,
    load_config,
    quantize_8bit,
    read_names,
    save_grid,
    sync_device,
)


def build_generator(cfg, device):
    m = cfg["model"]["unet"]
    return UNetGenerator(
        base_channels=int(m["base_channels"]),
        channel_multipliers=tuple(m["channel_multipliers"]),
        num_res_blocks=int(m["num_res_blocks"]),
        num_groups=int(m["num_groups"]),
        dropout=float(m.get("dropout", 0.0)),
    ).to(device)


def load_generator(cfg, stage, device):
    ckpt = Path(cfg["paths"]["checkpoints"]) / f"{stage}_best.pt"
    if not ckpt.exists():
        raise FileNotFoundError(
            f"Missing checkpoint {ckpt}. Train the '{stage}' stage first "
            f"(or run `python train.py --smoke`)."
        )
    G = build_generator(cfg, device)
    state = torch.load(ckpt, map_location=device)
    G.load_state_dict(state["generator"])
    G.eval()
    return G, ckpt


@torch.no_grad()
def timed_generate(G, damaged, device):
    damaged = damaged.to(device)
    sync_device(device)
    t0 = time.perf_counter()
    out = quantize_8bit(G.generate(damaged))
    sync_device(device)
    t1 = time.perf_counter()
    return out.cpu(), (t1 - t0)


@torch.no_grad()
def run_evaluate(cfg, allow_stub=False):
    device = get_device(cfg["training"]["device_order"])
    processed = Path(cfg["data"]["processed_dir"])
    eval_dir = Path(cfg["paths"]["outputs"]) / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)

    # Load both generators (clear message if missing).
    G_l1, l1_ckpt = load_generator(cfg, "l1", device)
    G_gan, gan_ckpt = load_generator(cfg, "gan", device)
    lpips_model = get_lpips(device, allow_stub=allow_stub)

    names = read_names(processed / "test.txt")
    ds = FaceDataset("test", cfg, mode="eval")
    # Evaluation and timing are deliberately per-image (batch size 1), as
    # required by the task; this also keeps the per-image CSV aligned with names.
    loader = get_loader(
        "test", cfg, mode="eval", batch_size=1,
        num_workers=0, shuffle=False,
    )

    rows = []
    base_psnr, base_ssim, base_lp = [], [], []
    l1_psnr, l1_ssim, l1_lp, l1_time = [], [], [], []
    gan_psnr, gan_ssim, gan_lp, gan_time = [], [], [], []

    # Metrics return length-B arrays/tensors; flatten to a single scalar.
    def sc(x):
        return float(np.asarray(x).reshape(-1)[0])

    for name, (damaged, clean) in zip(names, loader):
        damaged = damaged.to(device)
        clean = clean.to(device)

        # baseline = the damaged input itself
        base_psnr.append(sc(_psnr(damaged, clean)))
        base_ssim.append(sc(_ssim(damaged, clean)))
        base_lp.append(sc(lpips_model(damaged, clean)))

        l1_out, dt_l1 = timed_generate(G_l1, damaged, device)
        l1_psnr.append(sc(_psnr(l1_out, clean)))
        l1_ssim.append(sc(_ssim(l1_out, clean)))
        l1_lp.append(sc(lpips_model(l1_out, clean)))
        l1_time.append(dt_l1)

        gan_out, dt_gan = timed_generate(G_gan, damaged, device)
        gan_psnr.append(sc(_psnr(gan_out, clean)))
        gan_ssim.append(sc(_ssim(gan_out, clean)))
        gan_lp.append(sc(lpips_model(gan_out, clean)))
        gan_time.append(dt_gan)

        rows.append([
            name,
            f"{base_psnr[-1]:.4f}", f"{l1_psnr[-1]:.4f}", f"{gan_psnr[-1]:.4f}",
            f"{base_ssim[-1]:.4f}", f"{l1_ssim[-1]:.4f}", f"{gan_ssim[-1]:.4f}",
            f"{base_lp[-1]:.4f}", f"{l1_lp[-1]:.4f}", f"{gan_lp[-1]:.4f}",
            f"{l1_time[-1]:.6f}", f"{gan_time[-1]:.6f}",
        ])

    # ---- per-image CSV ----
    header = [
        "filename", "baseline_psnr", "l1_psnr", "gan_psnr",
        "baseline_ssim", "l1_ssim", "gan_ssim",
        "baseline_lpips", "l1_lpips", "gan_lpips",
        "l1_time_s", "gan_time_s",
    ]
    csv_path = eval_dir / "metrics.csv"
    with open(csv_path, "w", newline="") as f:
        import csv

        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)

    # ---- summary (means) ----
    def mean(x):
        return float(np.mean(x))

    summary = {
        "Damaged input (baseline)": (mean(base_psnr), mean(base_ssim), mean(base_lp), 0.0),
        "L1 U-Net": (mean(l1_psnr), mean(l1_ssim), mean(l1_lp), mean(l1_time)),
        "GAN": (mean(gan_psnr), mean(gan_ssim), mean(gan_lp), mean(gan_time)),
    }

    md = [f"# Face Restoration - Evaluation ({len(names):,} test pairs)", ""]
    md.append("| Method | PSNR (dB, higher=better) | SSIM (higher=better) | LPIPS (lower=better) | Inference (s/img, bs=1) |")
    md.append("|---|---|---|---|---|")
    for method, (p, s, l, t) in summary.items():
        md.append(f"| {method} | {p:.2f} | {s:.4f} | {l:.4f} | {t:.4f} |")
    md.append("")
    md.append("> The GAN may score lower PSNR but better LPIPS than L1-only; both are reported as produced.")
    md_path = eval_dir / "metrics.md"
    md_path.write_text("\n".join(md))

    print(f"[eval] wrote {csv_path} and {md_path}")
    for method, (p, s, l, t) in summary.items():
        print(f"  {method:24s} PSNR={p:.2f}  SSIM={s:.4f}  LPIPS={l:.4f}  t={t:.4f}s")

    # ---- example grid (first N): damaged | L1 | GAN | clean ----
    n_ex = min(int(cfg["eval"]["grid_examples"]), len(ds))
    ex_grid = []
    for i in range(n_ex):
        d, c = ds[i]
        l1_o, _ = timed_generate(G_l1, d.unsqueeze(0), device)
        gan_o, _ = timed_generate(G_gan, d.unsqueeze(0), device)
        ex_grid += [d, l1_o[0], gan_o[0], c]
    save_grid(eval_dir / "example_grid.png", ex_grid, nrow=4)

    # ---- worst grid by GAN LPIPS (top-N), damaged | GAN | clean ----
    n_worst = min(int(cfg["eval"]["num_worst"]), len(ds))
    worst_idx = np.argsort(np.array(gan_lp))[::-1][:n_worst]
    worst_grid = []
    for i in worst_idx:
        d, c = ds[int(i)]
        gan_o, _ = timed_generate(G_gan, d.unsqueeze(0), device)
        worst_grid += [d, gan_o[0], c]
    save_grid(eval_dir / "worst_grid.png", worst_grid, nrow=3)

    print(f"[eval] wrote {eval_dir / 'example_grid.png'} and {eval_dir / 'worst_grid.png'}")
    return summary


def main():
    cfg = load_config(REPO_ROOT / "config.yaml")
    try:
        run_evaluate(cfg, allow_stub=False)
    except FileNotFoundError as e:
        print(f"ERROR: {e}")
        sys.exit(1)
    except RuntimeError as e:
        # Missing LPIPS package/weights and other explicit runtime failures.
        print(f"ERROR: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
