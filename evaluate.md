# Evaluating fwDiT

The paper reports FID, sFID, Inception Score, precision and recall from the standard ADM evaluation suite
([openai/guided-diffusion `evaluations/`](https://github.com/openai/guided-diffusion/tree/main/evaluations)), on
50,000 samples against the ImageNet training-set reference batches.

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

## Paper numbers (FID-50k, 250 NFE)

| Model | Preset | Steps | s | F-CFG | FID |
|---|---|---|---|---|---|
| DiT-XL/2 256 | `fwdit` | 205 | 1 | - | 3.02 |
| | `fwdit+AS` | 205 | 0.75 | - | 1.95 |
| | `fwdit+AS+F-CFG` | 168 | 0.65 | w = 2.6, t >= 0.5 | 1.58 |
| SiT-XL/2 256 | `fwdit` | 205 | 1 | - | 1.74 |
| | `fwdit+F-CFG` | 146 | 1 | w = 1.6, t >= 0.5 | 1.59 |
| REPA (SiT-XL/2) 256 | `fwdit` | 205 | 1 | - | 1.36 |
| | `fwdit+F-CFG` | 146 | 1 | w = 1.6, t >= 0.5 | 1.30 |
| SiT-XL/2 512 | `fwdit` | 205 | 1 | - | 3.04 |
| | `fwdit+AS` | 205 | 0.95 | - | 2.98 |

FID differs by about 0.1 to 0.2 between seeds and GPU types. The paper's numbers come from NVIDIA RTX PRO 6000 GPUs.
