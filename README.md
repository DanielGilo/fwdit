# fwDiT: Boosting Diffusion Transformers with Cross-Step Feature Forwarding

*(placeholder: paper link, teaser, and results to come)*

fwDiT briefly fine-tunes a pre-trained diffusion transformer so that the late-layer features it computes at one
sampling step are forwarded to the next as an extra input. This repository has the models, the sampling code and the
evaluation scripts. The training code will follow.

## Models

| Model | Hugging Face | FID-50k (unguided) |
|---|---|---|
| DiT-XL/2 256 | `danielgilo/fwdit-dit-xl-2-256` | 1.95 |
| SiT-XL/2 256 | `danielgilo/fwdit-sit-xl-2-256` | 1.74 |
| REPA (SiT-XL/2) 256 | `danielgilo/fwdit-repa-sit-xl-2-256` | 1.36 |
| SiT-XL/2 512 | `danielgilo/fwdit-sit-xl-2-512` | 2.98 |

## Usage

```bash
pip install torch timm diffusers huggingface_hub safetensors
python sample.py --model danielgilo/fwdit-sit-xl-2-256 --out samples.png
```

```python
import torch
from fwdit import FwDiT, sample, load_vae, decode

model = FwDiT.from_pretrained("danielgilo/fwdit-sit-xl-2-256").cuda()
y = torch.tensor([207, 360, 387, 974], device="cuda")
images = decode(load_vae("cuda"), sample(model, y))                      # the paper's default settings
images = decode(load_vae("cuda"), sample(model, y, preset="fwdit+F-CFG"))
```

Evaluation (FID with the ADM suite): see [evaluate.md](evaluate.md).

## Code

- `fwdit/model.py`: `FwDiT`, the pre-trained backbone with the projector psi and the adapters phi.
- `fwdit/sampling.py`: the single-pass sampler with F-CFG and CFG, and the solvers (DDPM for DiT, the SDE for SiT
  and REPA).
- `fwdit/backbones/`: the upstream DiT, SiT and REPA model definitions, verbatim.

## License

The code is MIT (see LICENSE), except for `fwdit/backbones/`, whose files keep their upstream licenses
(third_party/LICENSES/). DiT and its derived checkpoint are CC BY-NC 4.0.
