# fwDiT: Boosting Diffusion Transformers with Cross-Step Feature Forwarding

**Daniel Gilo, Noam Rotstein, Or Litany** · Technion &amp; NVIDIA

[Project page](https://danielgilo.github.io/fwdit/) · [Paper](https://arxiv.org/abs/2612.02632) ·
[Models](https://huggingface.co/danielgilo)

![Left: pre-trained SiT-XL/2 (top) and fwDiT (bottom), same initial noise, no guidance. Right: unguided FID vs. model size, before and after fwDiT fine-tuning.](assets/teaser.png)

Diffusion transformers discard their rich internal features after each sampling step. fwDiT forwards them to the next
step instead. After about two epochs of fine-tuning, the models beat the original guided models without any guidance.

This repository has the models, sampling and evaluation code. Training code will follow.

## Models

Class-conditional ImageNet, FID-50k (lower is better), 250 network evaluations.

| Model | Original | Original + CFG | **fwDiT** | fwDiT + F-CFG |
|---|---|---|---|---|
| [DiT-XL/2, 256](https://huggingface.co/danielgilo/fwdit-dit-xl-2-256) | 9.70 | 2.79 | **1.95** | 1.58 |
| [SiT-XL/2, 256](https://huggingface.co/danielgilo/fwdit-sit-xl-2-256) | 8.67 | 2.29 | **1.74** | 1.59 |
| [REPA, 256](https://huggingface.co/danielgilo/fwdit-repa-sit-xl-2-256) | 6.00 | 1.45 | **1.36** | 1.30 |
| [SiT-XL/2, 512](https://huggingface.co/danielgilo/fwdit-sit-xl-2-512) | 9.69 | | **2.98** | |

## Install

```bash
git clone https://github.com/DanielGilo/fwdit.git && cd fwdit
pip install -r requirements.txt
```

## Sample

```bash
python sample.py --model danielgilo/fwdit-sit-xl-2-256                        # the paper's setting
python sample.py --model danielgilo/fwdit-sit-xl-2-256 --preset fwdit+F-CFG   # with feature-space guidance
```

```python
import torch
from PIL import Image
from fwdit import FwDiT, sample, load_vae, decode

model = FwDiT.from_pretrained("danielgilo/fwdit-sit-xl-2-256").cuda()
images = decode(load_vae("cuda"), sample(model, torch.tensor([207, 360, 387, 974], device="cuda")))
Image.fromarray(images[0]).save("sample.png")
```

Run from the repository root. The model is downloaded on first use. Options: `--steps`, `--s` (adapter scale), `--fcfg` (feature-space CFG),
`--cfg` (CFG), `--classes`; see `python sample.py --help`.

## Evaluate

```bash
torchrun --nproc_per_node=8 generate.py --model danielgilo/fwdit-sit-xl-2-256 --out samples.npz   # 50k samples
python evaluate_dinov2.py --samples samples.npz --ref VIRTUAL_imagenet256_labeled.npz            # DINOv2 metrics
```

Inception metrics (FID, precision, recall) come from the ADM evaluator; [evaluate.md](evaluate.md) has both steps and the
reference batches.

## License

Code: MIT, except the backbone definitions in `fwdit/backbones/`, which keep their original licenses. Models: MIT,
except the DiT model, which is CC BY-NC 4.0 like the original DiT.

## Citation

```bibtex
@misc{gilo2026fwditboostingdiffusiontransformers,
      title={fwDiT: Boosting Diffusion Transformers with Cross-Step Feature Forwarding},
      author={Daniel Gilo and Noam Rotstein and Or Litany},
      year={2026},
      eprint={2612.02632},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2612.02632},
}
```
