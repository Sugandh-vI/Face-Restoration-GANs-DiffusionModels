"""Local Gradio demo for face restoration.

Upload a face (rough centre + alignment like CelebA). It is centre-cropped to a
square and resized to 64x64. Tick "Apply damage" to simulate a degraded upload
and see the clean original plus PSNR. Otherwise the upload is treated as the
degraded input. Shows the L1 U-Net and GAN outputs, enlarged, with timings.

Run with:  python app.py   (then open the printed local URL)
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[0]
sys.path.insert(0, str(REPO_ROOT))

from src.degrade import degrade  # noqa: E402
from src.metrics import psnr as _psnr  # noqa: E402
from src.models.unet import UNetGenerator  # noqa: E402
from src.utils import (  # noqa: E402
    get_device,
    load_config,
    pil_from_tensor,
    quantize_8bit,
    sync_device,
    tensor_from_pil,
)

G_L1, G_GAN, DEVICE, MISSING = None, None, None, None


def build_generator(cfg, device):
    m = cfg["model"]["unet"]
    return UNetGenerator(
        base_channels=int(m["base_channels"]),
        channel_multipliers=tuple(m["channel_multipliers"]),
        num_res_blocks=int(m["num_res_blocks"]),
        num_groups=int(m["num_groups"]),
        dropout=float(m.get("dropout", 0.0)),
    ).to(device)


def load_models():
    global G_L1, G_GAN, DEVICE, MISSING
    cfg = load_config(REPO_ROOT / "config.yaml")
    DEVICE = get_device(cfg["training"]["device_order"])
    ckpt_dir = Path(cfg["paths"]["checkpoints"])
    l1_ckpt = ckpt_dir / "l1_best.pt"
    gan_ckpt = ckpt_dir / "gan_best.pt"
    MISSING = None
    if not l1_ckpt.exists() or not gan_ckpt.exists():
        MISSING = (
            f"Checkpoints not found:\n  {l1_ckpt}\n  {gan_ckpt}\n"
            "Train first with `python train.py --stage l1` then "
            "`python train.py --stage gan`. The smoke run uses temporary "
            "checkpoints and does not create these files."
        )
        return
    # Training checkpoints are payload dictionaries, not bare state dicts.
    G_L1 = build_generator(cfg, DEVICE)
    G_L1.load_state_dict(torch.load(l1_ckpt, map_location=DEVICE)["generator"])
    G_L1.eval()
    G_GAN = build_generator(cfg, DEVICE)
    G_GAN.load_state_dict(torch.load(gan_ckpt, map_location=DEVICE)["generator"])
    G_GAN.eval()


def centre_crop_resize(pil: Image.Image, size=64) -> Image.Image:
    w, h = pil.size
    side = min(w, h)
    left = (w - side) // 2
    top = (h - side) // 2
    pil = pil.crop((left, top, left + side, top + side))
    return pil.resize((size, size), Image.Resampling.BICUBIC)


def to_display(tensor: torch.Tensor, scale=4) -> Image.Image:
    """Clamp to [-1,1], convert to PIL, and upscale for comfortable viewing."""
    pil = pil_from_tensor(tensor)
    if scale > 1:
        pil = pil.resize((pil.width * scale, pil.height * scale), Image.Resampling.BICUBIC)
    return pil


@torch.no_grad()
def process(image, apply_damage):
    if MISSING is not None:
        return None, None, None, None, MISSING
    if image is None:
        return None, None, None, None, "Please upload a face image."

    cfg = load_config(REPO_ROOT / "config.yaml")
    source_pil = image if isinstance(image, Image.Image) else Image.fromarray(np.asarray(image))
    clean_pil = centre_crop_resize(source_pil.convert("RGB"), 64)
    clean = tensor_from_pil(clean_pil)  # [-1,1]

    if apply_damage:
        # Simulate a degraded upload (random, app-side only).
        rng = np.random.default_rng()
        damaged = degrade(clean, rng, cfg["damage"])
        input_tensor = damaged
        clean_display = to_display(clean, scale=4)
    else:
        input_tensor = clean
        clean_display = None

    inp = input_tensor.unsqueeze(0).to(DEVICE)

    sync_device(DEVICE)
    t0 = time.perf_counter()
    l1_out = quantize_8bit(G_L1.generate(inp)).cpu()[0]
    sync_device(DEVICE)
    t1 = time.perf_counter()
    gan_out = quantize_8bit(G_GAN.generate(inp)).cpu()[0]
    sync_device(DEVICE)
    t2 = time.perf_counter()

    in_disp = to_display(input_tensor, scale=4)
    l1_disp = to_display(l1_out, scale=4)
    gan_disp = to_display(gan_out, scale=4)

    md = f"**Inference time** (batch size 1):  L1 = {t1 - t0:.3f}s   GAN = {t2 - t1:.3f}s\n"
    if apply_damage:
        # Metrics operate on BCHW batches; app outputs are single CHW images.
        l1_psnr = float(_psnr(l1_out.unsqueeze(0), clean.unsqueeze(0)).item())
        gan_psnr = float(_psnr(gan_out.unsqueeze(0), clean.unsqueeze(0)).item())
        md += f"\n**PSNR vs clean original**:  L1 = {l1_psnr:.2f} dB   GAN = {gan_psnr:.2f} dB"
    else:
        md += "\n*(No damage applied, so there is no clean reference to score against.)*"

    return in_disp, l1_disp, gan_disp, clean_display, md


def main():
    import gradio as gr

    load_models()

    with gr.Blocks(title="Face Restoration (GAN)") as demo:
        gr.Markdown(
            "# Face Restoration - GAN\n"
            "Upload a face **roughly centred and aligned** like CelebA. It is "
            "centre-cropped to a square and resized to 64x64. Tick **Apply damage** "
            "to simulate a degraded upload (you'll then also see the clean original "
            "and PSNR)."
        )
        with gr.Row():
            img_in = gr.Image(label="Upload face", type="numpy", height=320)
            apply = gr.Checkbox(label="Apply damage (simulate degraded upload)")
        btn = gr.Button("Restore")
        with gr.Row():
            out_in = gr.Image(label="Input", height=256)
            out_l1 = gr.Image(label="L1 U-Net", height=256)
            out_gan = gr.Image(label="GAN", height=256)
            out_clean = gr.Image(label="Clean original", height=256)
        out_md = gr.Markdown()
        btn.click(
            process, inputs=[img_in, apply],
            outputs=[out_in, out_l1, out_gan, out_clean, out_md],
        )

    demo.launch()


if __name__ == "__main__":
    main()
