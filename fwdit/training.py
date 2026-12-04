"""fwDiT fine-tuning: the two-pass training step and the backbones' own losses.

A training example (x_t, t, y) of the backbone's loss is predicted in two passes:
  feature pass     h^m = blocks 1..m of the adapted network (base + phi) on E(x_t), label y, no gradient;
                   u = LN(psi's blocks(h^m)), with gradient (psi learns through the prediction pass)
  prediction pass  the adapted network on h^0 = E(x_t) + W u, with gradient into phi and W
Label dropout (for classifier-free guidance, with the backbone's class_dropout_prob): a dropped example gets the null
label AND no forwarded features (u = 0), the unconditional pass of F-CFG and CFG at sampling time. The base is frozen;
psi (K blocks and W) and phi train. At initialisation (W = 0, B = 0) this is exactly the pre-trained network's own
training step, its label dropout included.

Losses (upstream code in fwdit/backbones/): DiT, GaussianDiffusion (noise prediction + learned variance); SiT, transport
(linear path, velocity); REPA, SILoss (linear path, velocity) plus proj_coeff times the alignment of its projector (on
the tokens after block encoder_depth of the prediction pass) with DINOv2 features of the clean image. REPA's projector
is a training-time head: it is trained along (as by REPA) and dropped from the exported model.
"""
import json
import os
import torch
import torch.nn as nn

from .model import FwDiT

CONFIGS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs")


def load_config(name):
    """configs/<name>.json, or a path to such a file."""
    return json.load(open(name if name.endswith(".json") else os.path.join(CONFIGS, f"{name}.json")))


def pretrained_path(cfg, directory, download=True):
    """The backbone's original checkpoint in `directory`, downloaded from cfg["init"]["url"] if missing."""
    path = os.path.join(directory, cfg["init"]["file"])
    if download and not os.path.exists(path):
        os.makedirs(directory, exist_ok=True)
        torch.hub.download_url_to_file(cfg["init"]["url"], path)
    return path


def build(cfg, pretrained):
    """A fresh fwDiT on the pre-trained backbone (state dict at `pretrained`): psi's blocks copied from the base's last
    K, W = 0, LoRA B = 0. -> TrainingModel."""
    model = FwDiT(backbone=cfg["backbone"], image_size=cfg["image_size"], num_classes=1000, K=cfg["K"], rank=cfg["rank"],
                  learn_sigma=cfg["learn_sigma"], sampling=cfg.get("sampling"))
    sd = torch.load(pretrained, map_location="cpu", weights_only=True)
    projector = None
    if model.backbone.family == "REPA":
        from .backbones.repa import build_mlp
        projector = build_mlp(model.base.pos_embed.shape[-1], 2048, 768)   # REPA's projector for DINOv2-B (z_dim 768)
        projector.load_state_dict({k[len("projectors.0."):]: sd.pop(k) for k in list(sd) if k.startswith("projectors.")})
    model.base.load_state_dict(sd)
    model.psi.blocks.load_state_dict(model.base.blocks[model.m:].state_dict())
    model.psi.requires_grad_(True)
    return TrainingModel(model, projector, cfg.get("encoder_depth"))


class TrainingModel(nn.Module):
    """forward(x_t, t, y): the two-pass prediction with label dropout, as the backbone's loss calls its network (DiT: noise
    and variance; SiT: velocity; REPA: (velocity, [projected tokens])). Wrap it in DDP."""

    def __init__(self, model, projector=None, encoder_depth=None):
        super().__init__()
        self.model, self.projector, self.encoder_depth = model, projector, encoder_depth
        self.eval()   # the label dropout is drawn in forward (in train mode the base would draw its own); no dropout layers

    def forward(self, x, t, y):
        m = self.model
        assert not m.training, "keep TrainingModel in eval mode"
        drop = torch.rand(x.shape[0], device=x.device) < m.base.y_embedder.dropout_prob   # the base's own draw
        keep = ~drop
        if keep.any():
            with torch.no_grad():
                h, c = m.trunk(x[keep], t[keep], y[keep])
            u_keep = m.features(h, c)
            u = u_keep.new_zeros(x.shape[0], *u_keep.shape[1:])
            u[keep] = u_keep
        else:   # every example dropped (small batches): u = 0, but psi still in the graph (zero gradient), as DDP requires
            with torch.no_grad():
                h, c = m.trunk(x[:1], t[:1], y[:1])
            u = 0 * m.features(h, c).expand(x.shape[0], -1, -1)
        y = torch.where(drop, torch.full_like(y, m.backbone.null_label), y)
        if self.projector is None:
            return m(x, t, y, u)
        zs = []

        def project(block, inputs, h):   # right after block encoder_depth, as in REPA's forward
            n, T, d = h.shape
            zs.append(self.projector(h.reshape(-1, d)).reshape(n, T, -1))
        hook = m.base.blocks[self.encoder_depth - 1].register_forward_hook(project)
        try:
            out = m(x, t, y, u)
        finally:
            hook.remove()
        return out, zs

    def trainable(self):
        """{name: parameter} of the fine-tuned weights (psi, phi; REPA: + the projector)."""
        return {n: p for n, p in self.named_parameters() if p.requires_grad}

    @torch.no_grad()
    def load_trainable(self, state):
        params = self.trainable()
        assert state.keys() == params.keys(), "checkpoint of another model"
        for n, p in params.items():
            p.copy_(state[n])


class Loss:
    """The backbone's training loss of TrainingModel `fn` on clean latents x with labels y (REPA: + zs, the DINOv2
    features of the clean images)."""

    def __init__(self, cfg):
        self.kind = cfg["loss"]
        if self.kind == "diffusion":
            from .backbones.dit_diffusion import create_diffusion
            self.diffusion = create_diffusion(timestep_respacing="")   # DiT: 1000 steps, linear schedule, learned sigma
        elif self.kind == "transport":
            from .backbones.sit_transport import create_transport
            self.transport = create_transport("Linear", "velocity")
        elif self.kind == "repa":
            from .backbones.repa_loss import SILoss
            self.siloss = SILoss(prediction="v", path_type="linear", weighting="uniform")
            self.proj_coeff = cfg["proj_coeff"]
        else:
            raise ValueError(f"unknown loss {self.kind!r}")

    def __call__(self, fn, x, y, zs=None):
        if self.kind == "diffusion":
            t = torch.randint(0, self.diffusion.num_timesteps, (x.shape[0],), device=x.device)
            return self.diffusion.training_losses(fn, x, t, dict(y=y))["loss"].mean()
        if self.kind == "transport":
            return self.transport.training_losses(fn, x, dict(y=y))["loss"].mean()
        denoising, proj = self.siloss(fn, x, dict(y=y), zs=zs)
        return denoising.mean() + self.proj_coeff * proj.mean()


class DINOv2:
    """REPA's alignment target ('dinov2-vit-b'; REPA's utils.load_encoders and train.preprocess_raw_image): DINOv2 ViT-B/14
    patch tokens of the clean uint8 image resized to 224 px, positional embedding resampled to 16 x 16, fp16 autocast.
    The hub code is pinned to the revision REPA was released with."""

    REPO = "facebookresearch/dinov2:e1277af2ba9496fbadf7aec6eba56e8d882d1e35"

    def __init__(self, device):
        import timm
        enc = torch.hub.load(self.REPO, "dinov2_vitb14", trust_repo=True, skip_validation=True)
        del enc.head
        enc.pos_embed.data = timm.layers.pos_embed.resample_abs_pos_embed(enc.pos_embed.data, [16, 16])
        enc.head = nn.Identity()
        self.enc = enc.to(device).eval().requires_grad_(False)

    @torch.no_grad()
    def __call__(self, image):
        from timm.data import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
        from torchvision.transforms import Normalize
        with torch.autocast("cuda", dtype=torch.float16):
            x = Normalize(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD)(image / 255.)
            x = torch.nn.functional.interpolate(x, 224, mode="bicubic")
            return [self.enc.forward_features(x)["x_norm_patchtokens"]]
