"""Sample a grid of images from an fwDiT checkpoint with the paper's settings (config.json), or your own.

  python sample.py --model danielgilo/fwdit-sit-xl-2-256                        # the model's default preset
  python sample.py --model danielgilo/fwdit-sit-xl-2-256 --preset fwdit+F-CFG   # another preset from config.json
  python sample.py --model ./fwdit-dit-xl-2-256 --adapter-scale 0.75 --fcfg 2.6 --fcfg-t-min 0.5 --steps 168
--model: a Hugging Face repo id or a local directory. Presets and knobs: s (adapter scale), fcfg (F-CFG weight w),
fcfg_t_min (F-CFG interval, t >= t_min with 0 = noise, 1 = data), cfg (CFG weight), steps.
"""
import argparse
import numpy as np
import torch
from PIL import Image

from fwdit import FwDiT, sample, settings, load_vae, decode


def main(a):
    torch.manual_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = FwDiT.from_pretrained(a.model).to(device)
    knobs = dict(steps=a.steps, s=a.s, fcfg=a.fcfg, fcfg_t_min=a.fcfg_t_min, cfg=a.cfg)
    print(f"{a.model}: {settings(model, a.preset, **knobs)}")
    y = torch.tensor([int(c) for c in a.classes.split(",")], device=device)
    images = decode(load_vae(device), sample(model, y, preset=a.preset, merge=not a.no_merge, **knobs))
    rows = [np.concatenate(list(images[i:i + a.cols]), axis=1) for i in range(0, len(images), a.cols)]
    rows[-1] = np.pad(rows[-1], ((0, 0), (0, rows[0].shape[1] - rows[-1].shape[1]), (0, 0)))
    Image.fromarray(np.concatenate(rows, axis=0)).save(a.out)
    print(f"saved {a.out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="danielgilo/fwdit-sit-xl-2-256")
    p.add_argument("--preset", default=None, help="a preset from config.json (default: the model's default)")
    p.add_argument("--steps", type=int)
    p.add_argument("--adapter-scale", type=float, dest="s", help="adapter scale s")
    p.add_argument("--fcfg", type=float, help="F-CFG weight w (1 = off)")
    p.add_argument("--fcfg-t-min", type=float, help="F-CFG only for t >= this (0 = noise, 1 = data)")
    p.add_argument("--cfg", type=float, help="CFG weight (1 = off)")
    p.add_argument("--classes", default="207,360,387,974,88,979,417,279", help="ImageNet class ids")
    p.add_argument("--cols", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-merge", action="store_true", help="keep the adapters unmerged (as the paper's runs)")
    p.add_argument("--out", default="samples.png")
    main(p.parse_args())
