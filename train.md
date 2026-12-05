# Training fwDiT

`train.py` fine-tunes a pre-trained diffusion transformer into fwDiT with the paper's recipe: it starts from the
backbone's original checkpoint, freezes it, and trains the projector psi (a copy of the last K = 6 blocks and the
zero-initialized map W) and the rank-32 LoRA adapters phi with the backbone's own loss. The recipe of each released
model is a small file in [`configs/`](configs):

| Config | Backbone | Loss | Steps | Batch | LR | Grad. clip | VAE | Flips |
|---|---|---|---|---|---|---|---|---|
| `dit-xl-2-256` | DiT-XL/2, 256 | noise prediction + learned variance | 8k | 256 | 1e-4 | - | ft-EMA | yes |
| `sit-xl-2-256` | SiT-XL/2, 256 | velocity | 10k | 256 | 1e-4 | - | ft-EMA | yes |
| `repa-sit-xl-2-256` | REPA (SiT-XL/2), 256 | velocity + 0.5 REPA alignment | 12k | 256 | 1e-4 | 1.0 | ft-MSE | no |
| `sit-xl-2-512` | SiT-XL/2, 512 | velocity | 10k | 256 | 1e-4 | - | ft-EMA | yes |

All use AdamW (betas 0.9, 0.999, no weight decay, constant learning rate), float32 with TF32 matmuls, and no EMA: the
paper evaluates the raw fine-tuned weights. REPA's alignment projector is trained along and dropped from the final model.
The training step (`fwdit/training.py`) matches the research code the paper's models were trained with: from the same
weights and random draws, it gives the same loss and bit-identical gradients for all four configs.

## 1. Data

ImageNet-1k's training set (ILSVRC 2012, 1.28M images) as an image folder, `train/<class>/<image>.JPEG`, as for DiT and
SiT. To get it, accept the terms and download `ILSVRC2012_img_train.tar` (138 GB) from
[image-net.org](https://image-net.org/download-images.php), then unpack the per-class archives:

```bash
mkdir -p imagenet/train && tar -xf ILSVRC2012_img_train.tar -C imagenet/train
cd imagenet/train && for f in *.tar; do mkdir "${f%.tar}" && tar -xf "$f" -C "${f%.tar}" && rm "$f"; done
```

The class folders (`n01440764`, ...) in sorted order are the class labels 0-999, as in DiT and SiT. The images are
center-cropped as in ADM and encoded with the Stable Diffusion VAE on the fly. Optionally, encode them once and train
from the stored VAE posteriors instead (every step still draws a fresh sample from them):

```bash
torchrun --nproc_per_node=8 prepare_latents.py --model sit-xl-2-256 --data-path /path/to/imagenet/train --out latents/256-ema-flip
```

This takes 84 GB at 256 px with flips (DiT and SiT share it) and 42 GB without flips (REPA). REPA also reads the images
for its alignment target, so it needs `--data-path` either way.

## 2. Train

```bash
torchrun --nproc_per_node=4 train.py --model sit-xl-2-256 --data-path /path/to/imagenet/train --out runs/sit-xl-2-256
torchrun --nproc_per_node=4 train.py --model dit-xl-2-256 --data-path /path/to/imagenet/train --out runs/dit-xl-2-256
torchrun --nproc_per_node=8 train.py --model repa-sit-xl-2-256 --data-path /path/to/imagenet/train --out runs/repa
torchrun --nproc_per_node=8 train.py --model sit-xl-2-512 --data-path /path/to/imagenet/train --out runs/sit-xl-2-512 \
    --micro-batch-size 16
```

Use `--latents latents/256-ema-flip` instead of `--data-path` for pre-encoded data. The original checkpoint is
downloaded to `--pretrained-dir` (default `pretrained/`) on first use. The global batch is always 256;
`--micro-batch-size` (per GPU and forward pass) accumulates gradients to fit memory: 32 per GPU at 256 px needs about
26 GB. `--steps`, `--lr` and `--global-batch-size` override the config.

Expected compute: SiT-XL/2 at 256 px (10k steps) takes about 3 hours on 4 RTX PRO 6000 GPUs and about 6 hours on 4 L40;
DiT-XL/2 and REPA take about as long per step; SiT-XL/2 at 512 px takes about 14 hours on 8 L40S. The gains appear
early: a few hundred steps already improve FID substantially (paper, quick adaptation).

The run writes `log.txt`, a checkpoint every `--ckpt-every` steps (default 1000) in `checkpoints/`, and the final model in
`model/`. To continue an interrupted run, pass its last checkpoint:

```bash
torchrun --nproc_per_node=4 train.py --resume runs/sit-xl-2-256/checkpoints/0005000.pt --data-path /path/to/imagenet/train --out runs/sit-xl-2-256
```

The resumed run is identical to an uninterrupted one (same batches, flips, noise and weights) on the same number of GPUs
and micro-batch size.

## 3. Sample and evaluate

`model/` has the format of the released models, so `sample.py` and `generate.py` take it directly; the presets in its
`config.json` are the paper's sampling settings for that backbone. `export.py` converts any intermediate checkpoint:

```bash
python export.py --ckpt runs/sit-xl-2-256/checkpoints/0005000.pt --out fwdit-sit-5k
python sample.py --model fwdit-sit-5k
torchrun --nproc_per_node=8 generate.py --model fwdit-sit-5k --out fwdit-sit-5k.npz
```

Then score as in [evaluate.md](evaluate.md).
