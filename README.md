# Face Restoration — GAN pipeline

A self-supervised 64×64 face-restoration pipeline built with PyTorch. A damaged
face is degraded from a clean CelebA image, and a residual U-Net learns to recover
the clean image. Training has an L1 stage followed by a conditional PatchGAN
stage. The Gradio app runs both generators on an uploaded image.

**Current scope:** GAN only; no diffusion model is included. Data loading and
evaluation code are kept separate so another model can reuse them later.

## Quick start

See **[RUN.md](RUN.md)** for complete macOS setup, dataset preparation, commands,
outputs, flags, and verification notes.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -r requirements-dev.txt

python -m src.prepare_data       # requires the local CelebA dataset
python train.py --stage l1
python train.py --stage gan
python evaluate.py
python app.py
```

For an offline pipeline check that does not need CelebA:

```bash
python train.py --smoke
pytest
```

Smoke/test runs use temporary fake data and a temporary LPIPS stub. Real training
and evaluation require the real LPIPS package and AlexNet weights; they fail with
a clear error rather than silently using that stub.

## Layout

```text
config.yaml                 # data, damage, model, training, eval, and paths
src/
  prepare_data.py           # official-split sampling and PNG preparation
  degrade.py                # single tensor-in/tensor-out damage function
  data.py                   # train/eval datasets and deterministic loaders
  metrics.py                # PSNR, SSIM, and real/stub LPIPS handling
  models/unet.py            # residual U-Net generator
  models/discriminator.py   # conditional spectral-norm PatchGAN
train.py                    # L1/GAN training, resume, overfit, benchmark, smoke
evaluate.py                 # baseline/L1/GAN metrics and grids
app.py                      # local Gradio demo
tests/                      # offline unit and end-to-end smoke tests
```

Checkpoints, processed images, logs, and evaluation outputs are intentionally
ignored by Git. The official `data/list_eval_partition.txt` split file is kept in
the repository; CelebA images are not.

## Reproducibility and safety

- Damage uses tensor inputs/outputs in `[-1, 1]`, applies blur → downscale/upscale
  → noise → JPEG, and always returns 8-bit-quantised output.
- Validation/test damage is seeded from `(42, filename)`; training damage is
  seeded from `(42, epoch, sample index)`, independently of DataLoader workers.
- `--overfit 16` fixes the pairs and their damage and disables flipping.
- Overfit, benchmark, and smoke runs are isolated from real checkpoints/logs.
- Device selection follows `mps`, then `cpu`; macOS spawn-safe dataset/worker
  objects and `__main__` guards are used.

No full training or real evaluation was run in the sandbox. See RUN.md for the
exact verification status and the real-LPIPS download limitation.
