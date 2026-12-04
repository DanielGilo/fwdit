"""Convert a training checkpoint of train.py into a model for sample.py and generate.py (config.json + model.safetensors,
the format of the released models).

  python export.py --ckpt runs/sit-xl-2-256/checkpoints/0010000.pt --out fwdit-sit-xl-2-256
"""
import argparse
import torch

from fwdit import training


def main(a):
    state = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    cfg = state["config"]
    net = training.build(cfg, training.pretrained_path(cfg, a.pretrained_dir))
    net.load_trainable(state["trainable"])
    net.model.save_pretrained(a.out)
    print(f"saved {a.out} (step {state['step']})")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--pretrained-dir", default="pretrained", help="where the original backbone checkpoints are kept")
    main(p.parse_args())
