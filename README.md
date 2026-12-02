# fwDiT: Boosting Diffusion Transformers with Cross-Step Feature Forwarding

**Daniel Gilo, Noam Rotstein, Or Litany** · Technion &amp; NVIDIA

[Project page](https://danielgilo.github.io/fwdit/) · [Paper (PDF)](https://danielgilo.github.io/fwdit/static/fwdit.pdf) ·
[Models on Hugging Face](https://huggingface.co/danielgilo)

![Pre-trained SiT-XL/2 (top) and fwDiT after two more epochs (bottom), same initial noise, no guidance](assets/teaser.jpg)

Each sampling step of a diffusion transformer computes rich late-layer features and then discards them. fwDiT forwards
them to the next step instead: a projector ψ maps them to features **f** that are added to the next step's input
tokens, and a LoRA adapter φ on the frozen pre-trained model learns to use them. About two epochs of fine-tuning are
enough for the unguided models to beat the guided pre-trained ones.

This repository has the models, sampling and evaluation code. Training code will follow.

## Results

Class-conditional ImageNet, FID-50k at 250 network evaluations (ADM suite).

| Model | Checkpoint | Pre-trained | Pre-trained + CFG | **fwDiT** | fwDiT + F-CFG |
|---|---|---|---|---|---|
| DiT-XL/2, 256 | [`danielgilo/fwdit-dit-xl-2-256`](https://huggingface.co/danielgilo/fwdit-dit-xl-2-256) | 9.70 | 2.79 | **1.95**¹ | 1.58¹ |
| SiT-XL/2, 256 | [`danielgilo/fwdit-sit-xl-2-256`](https://huggingface.co/danielgilo/fwdit-sit-xl-2-256) | 8.67 | 2.29 | **1.74** | 1.59 |
| REPA (SiT-XL/2), 256 | [`danielgilo/fwdit-repa-sit-xl-2-256`](https://huggingface.co/danielgilo/fwdit-repa-sit-xl-2-256) | 6.00 | 1.45 | **1.36** | 1.30 |
| SiT-XL/2, 512 | [`danielgilo/fwdit-sit-xl-2-512`](https://huggingface.co/danielgilo/fwdit-sit-xl-2-512) | 9.69 | | **2.98**¹ | |

¹ With adapter scaling: DiT s = 0.75 (0.65 with F-CFG), SiT-XL/2 512 s = 0.95.

## Install

```bash
git clone https://github.com/DanielGilo/fwdit.git && cd fwdit
pip install -r requirements.txt
```

## Download

Nothing to do: the checkpoints are downloaded (and cached) automatically the first time a model is used, e.g. by
`--model danielgilo/fwdit-sit-xl-2-256`. No Hugging Face account or token is needed. To work offline, download once and
pass the local directory instead:

```bash
hf download danielgilo/fwdit-sit-xl-2-256 --local-dir checkpoints/fwdit-sit-xl-2-256
```

Each checkpoint is self-contained (the pre-trained network, ψ and φ, fp32) and its `config.json` holds the paper's
sampling settings as presets.

## Sample

```bash
python sample.py --model danielgilo/fwdit-sit-xl-2-256                         # the paper's default setting
python sample.py --model danielgilo/fwdit-sit-xl-2-256 --preset fwdit+F-CFG    # another preset from config.json
python sample.py --model danielgilo/fwdit-dit-xl-2-256 --s 0.5 --steps 50      # your own settings
```

```python
import torch
from fwdit import FwDiT, sample, load_vae, decode

model = FwDiT.from_pretrained("danielgilo/fwdit-sit-xl-2-256").cuda()
y = torch.tensor([207, 360, 387, 974], device="cuda")            # ImageNet class ids
images = decode(load_vae("cuda"), sample(model, y))                # uint8 images, the paper's default setting
```

Settings: `s`, the adapter scale (1: as trained; 0: the frozen pre-trained weights with the forwarded features),
`fcfg` and `fcfg_t_min`, feature-space CFG (weight w, applied for t ≥ t_min), `cfg`, standard CFG, and `steps`.
`sample` merges the adapters into the weights for the chosen `s`, so each block runs as fast as the pre-trained one.

## Evaluate

```bash
torchrun --nproc_per_node=8 generate.py --model danielgilo/fwdit-sit-xl-2-256 --out fwdit-sit-256.npz   # 50k samples
python guided-diffusion/evaluations/evaluator.py VIRTUAL_imagenet256_labeled.npz fwdit-sit-256.npz
```

See [evaluate.md](evaluate.md) for the evaluator setup, the reference batches and the paper's numbers for every
preset.

## Code

- `fwdit/model.py`: `FwDiT`, the pre-trained backbone with the projector ψ and the adapters φ (`merge_adapters(s)`).
- `fwdit/sampling.py`: the single-pass sampler with F-CFG and CFG, and the solvers (DDPM for DiT, the SDE for SiT and
  REPA).
- `fwdit/backbones/`: the upstream DiT, SiT and REPA model definitions, verbatim.
- `tests/`: unit tests, and reference outputs that check an installation reproduces our samplers
  (`FWDIT_CHECKPOINTS=hub pytest tests`).

## License

The code is MIT (LICENSE), except `fwdit/backbones/`, whose files keep their upstream licenses
(third_party/LICENSES/). The DiT checkpoint is derived from DiT and is CC BY-NC 4.0; the other checkpoints are MIT.

## Citation

```bibtex
@article{gilo2026fwdit,
  title   = {fwDiT: Boosting Diffusion Transformers with Cross-Step Feature Forwarding},
  author  = {Gilo, Daniel and Rotstein, Noam and Litany, Or},
  journal = {arXiv preprint},
  year    = {2026}
}
```
