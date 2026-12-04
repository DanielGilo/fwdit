"""The training step on small random backbones (CPU):  pytest tests/test_training.py"""
import pytest
import torch

from fwdit import training
from fwdit.backbones import Backbone

CONFIGS = {   # small stand-ins for the paper's configs (same losses)
    "DiT-S/2": dict(learn_sigma=True, loss="diffusion"),
    "SiT-S/2": dict(learn_sigma=True, loss="transport"),
    "REPA-SiT-B/2": dict(learn_sigma=False, loss="repa", proj_coeff=0.5, encoder_depth=8),
}


def upstream_net(backbone, seed=0):
    """The plain upstream network (REPA: with its projector) with random non-zero weights (the upstream init zeroes adaLN
    and the final layer)."""
    torch.manual_seed(seed)
    if backbone.startswith("REPA"):
        from fwdit.backbones.repa import SiT_models
        net = SiT_models["SiT-B/2"](input_size=8, num_classes=1000, use_cfg=True, z_dims=[768], fused_attn=False,
                                    qk_norm=False)
    else:
        net = Backbone(backbone, 64, 1000, CONFIGS[backbone]["learn_sigma"]).net
    with torch.no_grad():
        for p in net.parameters():
            p.normal_(0, 0.05)
    return net


def fresh(backbone, tmp_path):
    """train.py's model (training.build) on that network, and the network in train mode (its own label dropout)."""
    net = upstream_net(backbone)
    path = tmp_path / "pretrained.pt"
    torch.save(net.state_dict(), path)
    cfg = dict(backbone=backbone, image_size=64, K=3, rank=4, **CONFIGS[backbone])
    return cfg, training.build(cfg, str(path)), net.train()


def batch(n=8):
    g = torch.Generator().manual_seed(1)
    return torch.randn(n, 4, 8, 8, generator=g), torch.randint(0, 1000, (n,), generator=g)


@pytest.mark.parametrize("backbone", list(CONFIGS))
def test_init_is_the_pretrained_training_step(backbone, tmp_path):
    """At initialisation (W = 0, B = 0) the training step is the pre-trained network's own, bit for bit: the same loss
    (with the same random draws, the label dropout included) and the same prediction."""
    cfg, model, net = fresh(backbone, tmp_path)
    x, y = batch()
    loss = training.Loss(cfg)
    zs = [torch.randn(x.shape[0], 16, 768)] if cfg["loss"] == "repa" else None
    out = []
    for fn in (model, net):
        torch.manual_seed(2)
        out.append(loss(fn, x, y, zs))
    assert torch.equal(out[0], out[1])
    t = torch.rand(x.shape[0]) if cfg["loss"] != "diffusion" else torch.randint(0, 1000, (x.shape[0],))
    torch.manual_seed(3); ours = model(x, t, y)
    torch.manual_seed(3); ref = net(x, t, y)
    if isinstance(ref, tuple):   # REPA: (velocity, projected tokens)
        assert torch.equal(ours[0], ref[0]) and torch.equal(ours[1][0], ref[1][0])
    else:
        assert torch.equal(ours, ref)


@pytest.mark.parametrize("backbone", list(CONFIGS))
@torch.no_grad()
def test_label_dropout(backbone, tmp_path):
    """Kept examples: the prediction reads the features of a conditional feature pass; dropped ones: the null label and
    no forwarded features."""
    cfg, model, _ = fresh(backbone, tmp_path)
    m = model.model
    for p in [m.psi.proj.weight] + [l.B for l in m.phi.modules() if hasattr(l, "B")]:
        p.normal_(0, 0.05)
    x, y = batch(16)
    t = torch.rand(x.shape[0]) if cfg["loss"] != "diffusion" else torch.randint(0, 1000, (x.shape[0],))
    torch.manual_seed(4); out = model(x, t, y)
    out = out[0] if isinstance(out, tuple) else out
    torch.manual_seed(4); drop = torch.rand(x.shape[0]) < m.base.y_embedder.dropout_prob
    keep = ~drop
    assert drop.any() and keep.any()
    u = m.features(*m.trunk(x[keep], t[keep], y[keep]))
    assert torch.allclose(out[keep], m(x[keep], t[keep], y[keep], u), atol=1e-5)
    null = torch.full_like(y[drop], m.backbone.null_label)
    assert torch.allclose(out[drop], m(x[drop], t[drop], null), atol=1e-5)


def test_trainable(tmp_path):
    """psi (K blocks + W) and phi train; psi starts as a copy of the base's last K blocks; the base is frozen."""
    _, model, net = fresh("SiT-S/2", tmp_path)
    names = model.trainable().keys()
    assert {n.split(".")[1] for n in names} == {"psi", "phi"} and "model.psi.proj.weight" in names
    assert not any(p.requires_grad for p in model.model.base.parameters())
    base = net.blocks[-3:].state_dict()
    assert all(torch.equal(v, base[k]) for k, v in model.model.psi.blocks.state_dict().items())


def test_every_example_dropped(tmp_path):
    """A batch without kept examples (possible with small micro-batches): the null label and no features for all, and psi
    still gets a (zero) gradient, as DDP needs every trainable parameter in every step."""
    _, model, _ = fresh("SiT-S/2", tmp_path)
    m = model.model
    m.base.y_embedder.dropout_prob = 1.0
    x, y = batch(4)
    t = torch.rand(4)
    out = model(x, t, y)
    with torch.no_grad():
        assert torch.allclose(out, m(x, t, torch.full_like(y, m.backbone.null_label)), atol=1e-6)
    out.square().mean().backward()
    assert all(p.grad is not None for p in model.trainable().values())
    assert all(not p.grad.any() for p in m.psi.blocks.parameters())
