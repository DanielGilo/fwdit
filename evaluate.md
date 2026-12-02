# Evaluating fwDiT

The paper reports FID, precision and recall in two feature spaces, on 50,000 samples:

- **Inception**: the standard ADM evaluation suite
  ([openai/guided-diffusion `evaluations/`](https://github.com/openai/guided-diffusion/tree/main/evaluations)),
  against the ImageNet training-set reference batches;
- **DINOv2**: the Frechet distance FD<sub>DINOv2</sub>, precision and recall in DINOv2 ViT-L/14 feature space
  ([Stein et al., 2023](https://arxiv.org/abs/2306.04675)), with `evaluate_dinov2.py`.

## 1. Generate 50,000 samples

```bash
torchrun --nproc_per_node=8 generate.py --model danielgilo/fwdit-sit-xl-2-256 --out fwdit-sit-256.npz
```

This uses the model's default preset from its `config.json` (the paper's settings at 250 NFE). Pass `--preset` or
the individual knobs to evaluate another setting, e.g. `--preset fwdit+F-CFG`. The output is an ADM-style batch:
`arr_0`, an N x H x W x 3 uint8 array.

## 2. Score with the ADM evaluator

```bash
git clone https://github.com/openai/guided-diffusion.git
pip install -r guided-diffusion/evaluations/requirements.txt    # TensorFlow; a separate environment is easiest

# reference batches (ImageNet training-set statistics)
wget https://openaipublic.blob.core.windows.net/diffusion/jul-2021/ref_batches/imagenet/256/VIRTUAL_imagenet256_labeled.npz
wget https://openaipublic.blob.core.windows.net/diffusion/jul-2021/ref_batches/imagenet/512/VIRTUAL_imagenet512.npz

python guided-diffusion/evaluations/evaluator.py VIRTUAL_imagenet256_labeled.npz fwdit-sit-256.npz
python guided-diffusion/evaluations/evaluator.py VIRTUAL_imagenet512.npz fwdit-sit-512.npz   # 512 x 512
```

## 3. Score in DINOv2 feature space

```bash
python evaluate_dinov2.py --samples fwdit-sit-256.npz --ref VIRTUAL_imagenet256_labeled.npz
python evaluate_dinov2.py --samples fwdit-sit-512.npz --ref VIRTUAL_imagenet512.npz   # 512 x 512
```

This runs in this repository's environment. FD<sub>DINOv2</sub> is measured against the statistics of the full ImageNet
training set, which are downloaded from [danielgilo/fwdit-eval](https://huggingface.co/datasets/danielgilo/fwdit-eval)
on first use. Precision and recall use the images of the ADM reference batch, as the Inception metrics do.

## Paper numbers (FID-50k, 250 NFE)

| Model | Preset | Steps | s | F-CFG | FID | P | R | FD<sub>DINOv2</sub> | P | R |
|---|---|---|---|---|---|---|---|---|---|---|
| DiT-XL/2 256 | `fwdit` | 205 | 1 | - | 3.02 | 0.739 | 0.658 | 96.5 | 0.755 | 0.673 |
| | `fwdit+AS` | 205 | 0.75 | - | 1.95 | 0.775 | 0.637 | 70.7 | 0.784 | 0.681 |
| | `fwdit+AS+F-CFG` | 168 | 0.65 | w = 2.6, t >= 0.5 | 1.58 | 0.792 | 0.629 | 54.9 | 0.813 | 0.658 |
| SiT-XL/2 256 | `fwdit` | 205 | 1 | - | 1.74 | 0.783 | 0.640 | 77.2 | 0.774 | 0.666 |
| | `fwdit+F-CFG` | 146 | 1 | w = 1.6, t >= 0.5 | 1.59 | 0.789 | 0.635 | 69.0 | 0.790 | 0.663 |
| REPA (SiT-XL/2) 256 | `fwdit` | 205 | 1 | - | 1.36 | 0.785 | 0.653 | 41.0 | 0.829 | 0.702 |
| | `fwdit+F-CFG` | 146 | 1 | w = 1.6, t >= 0.5 | 1.30 | 0.785 | 0.657 | 39.7 | 0.831 | 0.696 |
| SiT-XL/2 512 | `fwdit` | 205 | 1 | - | 3.04 | 0.807 | 0.609 | 72.7 | 0.941 | 0.712 |
| | `fwdit+AS` | 205 | 0.95 | - | 2.98 | 0.812 | 0.606 | 69.4 | 0.941 | 0.707 |

The first P and R are in Inception feature space, the second in DINOv2 feature space. FID differs by about 0.1 to 0.2 between seeds and GPU types. The paper's numbers come from NVIDIA RTX PRO 6000 GPUs.
