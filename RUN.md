# Run the GAN face-restoration pipeline

This repository currently implements the **GAN pipeline only**. It does not
include diffusion code. The dataset is not included and must not be downloaded
by the test or smoke commands.

## 1. Setup on macOS

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -r requirements-dev.txt
```

The runtime requirements include PyTorch, torchvision, NumPy, Pillow, SciPy,
PyYAML, LPIPS, and Gradio. The development requirements add pytest and
scikit-image (the scikit-image package is used only as a metric reference in
tests).

Put the CelebA aligned/cropped images and official partition file in this layout:

```text
data/
  img_align_celeba/          # 000001.jpg ... 202599.jpg
  list_eval_partition.txt
```

A nested `img_align_celeba/img_align_celeba/` directory is detected
automatically. The partition file maps each filename to official split `0`
(train), `1` (validation), or `2` (test).

**LPIPS note:** real training and evaluation require the `lpips` package and its
AlexNet weights. The first real initialization may download those weights from
PyTorch's weight host, so internet access is required unless they are already
cached. If the package or weights cannot be loaded, real training/evaluation
stops with an error before training; it never silently substitutes the test
stub. `python train.py --smoke` is the offline exception and uses a stub only in
the temporary smoke run.

## 2. Prepare the dataset

Run from the repository root:

```bash
python -m src.prepare_data
```

Expected result:

- samples 30,000 train, 5,000 validation, and 5,000 test images without
  replacement, using seed 42 and only each image's official split;
- writes the original CelebA filenames to
  `data/processed/{train,val,test}.txt`;
- center-crops to 178×178, resizes to 64×64 with bicubic antialiasing, and
  writes actual PNG files under `data/processed/<split>/clean/`;
- writes one reproducibly damaged PNG per validation/test image under
  `data/processed/<split>/damaged/`.

Processed image filenames use the source stem with a `.png` suffix (for
example, `000001.jpg` becomes `000001.png`); the split manifests retain the
original source filenames. Training damage is generated on the fly and is not
stored in a train damaged folder.

If a source image or partition file is missing, preparation stops with a clear
`FileNotFoundError` message.

## 3. Train

The normal two-stage sequence is:

```bash
python train.py --stage l1
python train.py --stage gan
```

The L1 stage trains the U-Net with L1 loss, Adam (learning rate `2e-4`, betas
`(0.9, 0.99)`), batch size 32, and 20 epochs by default. It keeps both the best
validation-PSNR checkpoint and a last checkpoint after every epoch.

The GAN stage starts from the best L1 generator, adds the conditional PatchGAN
discriminator, and uses hinge adversarial loss. The generator objective is
`1.0 * L1 + 0.01 * adversarial`; both optimizers use learning rate `1e-4` and
betas `(0.5, 0.999)`. It keeps the best validation-LPIPS checkpoint and a last
checkpoint after every epoch. The GAN last checkpoint contains the generator,
discriminator, both optimizers, epoch, and best score.

Useful optional commands:

```bash
# Memorise 16 fixed training pairs: fixed damage and no horizontal flip.
python train.py --stage l1 --overfit 16
python train.py --stage gan --overfit 16

# Time 50 steps and estimate seconds/epoch; works for either stage.
python train.py --stage l1 --benchmark
python train.py --stage gan --benchmark

# Continue from the appropriate last checkpoint.
python train.py --stage l1 --resume
python train.py --stage gan --resume
```

Overfit runs use `overfit_` checkpoint names and separate log/image names. Benchmark
runs do not write checkpoints or training logs. Smoke runs use a temporary
directory and never write to the real dataset, checkpoints, or outputs.

Training logs are CSV files under `outputs/logs/`; generator and discriminator
losses are separate columns. Each epoch also writes a fixed validation comparison
grid under `outputs/images/`. A NaN loss stops training with an explicit error.

Checkpoints are written to:

```text
checkpoints/l1_best.pt
checkpoints/l1_last.pt
checkpoints/gan_best.pt
checkpoints/gan_last.pt
```

## 4. Evaluate

After both best checkpoints exist:

```bash
python evaluate.py
```

Evaluation uses every image in the prepared test split (5,000 images in a full
preparation). It reports damaged-input baseline, L1 U-Net, and GAN results with
per-image PSNR, SSIM, LPIPS (AlexNet), and batch-size-1 inference time. Generated
outputs are quantised to 8-bit levels before PSNR/SSIM/LPIPS are computed and
averaged. LPIPS inputs are in `[-1, 1]`.

Outputs are written under `outputs/eval/`:

- `metrics.csv`: per-image measurements;
- `metrics.md`: mean summary table;
- `example_grid.png`: damaged, L1, GAN, and clean examples;
- `worst_grid.png`: worst cases by GAN LPIPS.

No metric values are produced by the smoke stub; use the real evaluation command
for real results.

## 5. Run the app

```bash
python app.py
```

Open the local URL printed by Gradio. Upload a face roughly centred and aligned
like CelebA. The app center-crops and resizes it to 64×64. Tick **Apply damage**
to simulate degradation; the app then also shows the clean original and PSNR.
It displays the input, L1 output, GAN output, and inference times. If either best
checkpoint is missing, the interface shows a clear training instruction instead
of attempting inference.

## 6. Offline tests and smoke test

```bash
pytest
# Or run the complete smoke pipeline directly:
python train.py --smoke
```

The tests use tiny fake CelebA-like datasets in temporary directories. They
check split sizes/official partitions, reproducible validation/test damage,
epoch- and worker-independent training damage, fixed overfit pairs, 8-bit
quantisation, model shapes, and PSNR/SSIM against scikit-image. The smoke test
runs preparation, both training stages, resume, and evaluation on CPU with a
temporary LPIPS stub. It removes its temporary directory and does not overwrite
real artifacts.

### Verification status in this sandbox

The offline smoke pipeline and tests were run on CPU. Both L1 and GAN benchmark
modes and the app's checkpoint-loading/inference path were also checked with
temporary synthetic data/checkpoints. No CelebA dataset, full training run, or
real 5,000-image evaluation was run here, so no real restoration metrics are
claimed. The real LPIPS/AlexNet path could not be verified because the sandbox
could not download the AlexNet weights; real runs intentionally fail clearly in
that situation instead of using the stub.
