# Task: Face Restoration (GAN pipeline)

Read this whole file before writing code. It is the only specification. `README.md` is a placeholder with no information.

## 1. Project

A face restoration app. A damaged 64×64 face goes in, a restored face comes out. The final project will compare a **GAN** and a **conditional diffusion model** on the same data.

**Your scope now is the GAN pipeline only. Do not write any diffusion code.** Diffusion will be a later task, so keep data loading and evaluation reusable by another model.

Training pairs are self-supervised: take a clean face, damage it with code, and train the model to recover the clean one.

## 2. Environment and hard rules

- Training runs on the owner's MacBook Air M4 with 16 GB RAM. Use PyTorch, device order `mps`, then `cpu`.
- You work in a sandbox and do **not** have the dataset. Never download it.
- **Do not run full training.** Only run the tests and the smoke test.
- Never commit images, checkpoints or run outputs.
- No pretrained restoration or generative models. Write the networks and losses yourself in PyTorch. The only exception is the `lpips` package, used for evaluation only.
- Never report metric values you did not produce by running code. Smoke test numbers are not results.
- If something here is ambiguous or seems wrong, ask before choosing.
- On macOS, data loader workers use spawn: keep a `__main__` guard and make datasets picklable.

## 3. Data

Dataset: **CelebA, aligned and cropped** (178×218 JPEG, 202,599 images), for non-commercial research use.

Layout on the owner's laptop:

```
data/
  img_align_celeba/          # 000001.jpg ... 202599.jpg (not in git)
  list_eval_partition.txt    # in git
```

- `list_eval_partition.txt` has one `filename split` pair per line: `0` train, `1` validation, `2` test.
- The unzipped folder may be nested as `img_align_celeba/img_align_celeba/`. Detect this.
- Sample, without replacement, with seed 42: **30,000 train, 5,000 val, 5,000 test**, each only from its official split.
- Save the chosen filenames to `data/processed/{train,val,test}.txt`.
- Center-crop to 178×178, resize to 64×64 (bicubic, antialiased), save as PNG in `data/processed/<split>/clean/`.
- Fail with a clear message if files are missing.

## 4. Damage (degradation)

One function, used by every split and by the app. Input and output are 64×64 RGB. Apply in this order:

| Step | Probability | Range |
|---|---|---|
| Gaussian blur | 0.5 | sigma 0.2 to 1.2 |
| Downscale, then upscale to 64 (bilinear or bicubic) | 0.8 | factor 1.0 to 2.0 |
| Gaussian noise | 0.5 | std 1 to 10 (on 0–255 scale) |
| JPEG compression | 0.5 | quality 60 to 95 |

- If no step is selected, apply the downscale step.
- **Train:** damage on the fly, different each epoch. Random horizontal flip is applied to the clean image first.
- **Val and test:** damage once, with a per-image seed derived from 42 and the filename (do not use Python's `hash()`), and save to `data/processed/<split>/damaged/`.
- Make sure data loader workers do not repeat the same random numbers.
- Tensors are in [-1, 1].

## 5. Models

**Generator: U-Net**

- Input: damaged image. Output: `input + network(input)`, so it learns the correction. Clamp to [-1, 1] for evaluation and display.
- Resolutions 64 → 32 → 16 → 8, channels 64, 128, 256, 256.
- 2 residual blocks per level, GroupNorm and SiLU, skip connections, nearest-neighbour upsampling followed by convolution.

**Discriminator: conditional PatchGAN**

- Input: damaged image concatenated with a clean or restored image (6 channels).
- 3–4 convolution layers starting at 64 channels, LeakyReLU, spectral normalisation. Output is a grid of scores.

## 6. Training, two stages

**Stage `l1`:** generator only, L1 loss. Adam, lr 2e-4, betas (0.9, 0.99), batch 32, 20 epochs. Keep the checkpoint with the best val PSNR.

**Stage `gan`:** start from the best `l1` generator.

- Hinge adversarial loss.
- Generator loss: `1.0 * L1 + 0.01 * adversarial`.
- Adam for both, lr 1e-4, betas (0.5, 0.999), 10 epochs.
- Keep the checkpoint with the best val LPIPS, and also the last one.

These are starting values. Put every setting in `config.yaml`.

**Required for both stages**

- `--resume`: restore models, optimisers, epoch and best score.
- `--overfit 16`: train on 16 fixed pairs to prove the model can learn them.
- `--benchmark`: run 50 steps and print seconds per step and estimated time per epoch.
- Log losses and val metrics to CSV. Log discriminator and generator losses separately.
- Each epoch, save a grid for 8 fixed val images: damaged | restored | clean.
- Stop with a clear error on NaN loss.

## 7. Evaluation

On the 5,000 test pairs, compare: **damaged input (baseline)**, **L1 U-Net**, **GAN**.

- PSNR, SSIM, LPIPS (AlexNet), and inference time per image at batch size 1 (synchronise the MPS device when timing).
- Save a CSV, a markdown table, an example grid and a grid of the worst cases by LPIPS.
- The GAN may score lower PSNR but better LPIPS than L1 only. Report whatever happens.

## 8. App

Gradio, run locally:

- Upload a face. Center-crop to square and resize to 64×64. It expects a face roughly centred and aligned as in CelebA; say so in the interface.
- Checkbox "Apply damage" for clean uploads.
- Show input, L1 output and GAN output, enlarged for viewing, with inference times.
- When damage was applied by the app, also show the clean original and PSNR.
- Show a clear message if checkpoints are missing.

## 9. Structure and commands

```
config.yaml
requirements.txt
src/
  data.py  degrade.py  prepare_data.py  metrics.py  utils.py
  models/unet.py  models/discriminator.py
train.py  evaluate.py  app.py
tests/
```

These commands must work:

```
python -m src.prepare_data
python train.py --stage l1 --overfit 16
python train.py --stage l1 --benchmark
python train.py --stage l1
python train.py --stage gan
python evaluate.py
python app.py
```

Checkpoints go in `checkpoints/`, logs and images in `outputs/`.

## 10. Testing in your sandbox

- `python train.py --smoke` and tests under `tests/` must create a tiny fake dataset (random images and a fake partition file) in a temporary folder, then run preparation, both training stages, resume and evaluation on CPU.
- Smoke runs must never overwrite real data, checkpoints or outputs.
- Test that: split sizes and official partitions are respected, val/test damage is reproducible, training damage varies, and model output shapes are correct.

## 11. Delivery

Work in this order, one commit per step: data and damage, U-Net and L1 training, discriminator and GAN training, evaluation, app, tests and docs.

At the end, write `RUN.md` with setup on macOS, each command in order, what output to expect and how to check it. Comment the code where the reason is not obvious, especially the losses and the training loop. Finally, tell the owner what you tested and what you could not test.