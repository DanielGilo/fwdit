"""Properties of FwDiT that need no checkpoint (small random backbones):  pytest tests/test_model.py"""
import pytest
import torch

from fwdit import FwDiT, FeatureForwarding
from fwdit.sampling import SOLVERS

BACKBONES = ["DiT-S/2", "SiT-S/2", "REPA-SiT-B/2"]   # (upstream REPA's S models do not build)


def tiny(backbone, seed=0, sampling=None):
    """A fwDiT on a small backbone with random (non-zero) base weights; psi and phi as freshly initialised."""
    torch.manual_seed(seed)
    model = FwDiT(backbone=backbone, image_size=64, K=3, rank=4, learn_sigma=not backbone.startswith("REPA"),
                  sampling=sampling)
    with torch.no_grad():   # the upstream init zeroes adaLN and the final layer: randomise to make outputs non-trivial
        for p in model.base.parameters():
            p.normal_(0, 0.05)
    return model.eval()


def upstream(model, backbone):
    """The plain upstream network with the same base weights (no hooks)."""
    from fwdit.backbones import Backbone
    net = Backbone(backbone, 64, 1000, learn_sigma=not backbone.startswith("REPA")).net
    net.load_state_dict(model.base.state_dict())
    return net.eval()


def inputs(model, n=2):
    g = torch.Generator().manual_seed(1)
    x = torch.randn(n, 4, 8, 8, generator=g)
    t = torch.tensor([500, 20]) if model.backbone.family == "DiT" else torch.tensor([0.3, 0.9])
    return x, t, torch.tensor([3, 1000])   # one label, one null label


@pytest.mark.parametrize("backbone", BACKBONES)
@torch.no_grad()
def test_fresh_model_is_the_base(backbone):
    """At initialisation (W = 0, B = 0) fwDiT is the pre-trained network, with or without forwarded features."""
    model = tiny(backbone)
    x, t, y = inputs(model)
    ref = upstream(model, backbone)(x, t, y)
    ref = ref[0] if isinstance(ref, tuple) else ref   # REPA also returns its alignment features
    u = model.features(*model.trunk(x, t, y))
    assert torch.equal(model(x, t, y), ref)
    assert torch.equal(model(x, t, y, u), ref)


@pytest.mark.parametrize("backbone", BACKBONES)
@torch.no_grad()
def test_merge_adapters(backbone):
    model = tiny(backbone)
    for lora in model.phi.modules():
        if hasattr(lora, "B"):
            lora.B.normal_(0, 0.05)
    x, t, y = inputs(model)
    weights = {k: v.clone() for k, v in model.base.state_dict().items()}
    for s in (1.0, 0.6):
        unmerged = model.set_adapter_scale(s)(x, t, y)
        merged = model.merge_adapters(s)(x, t, y)
        assert not torch.equal(unmerged, model.unmerge_adapters().set_adapter_scale(0.0)(x, t, y))   # adapters matter
        assert torch.allclose(merged, unmerged, atol=1e-5, rtol=1e-4)
    model.unmerge_adapters()
    assert all(torch.equal(v, weights[k]) for k, v in model.base.state_dict().items())


@torch.no_grad()
def test_save_load_roundtrip(tmp_path):
    model = tiny("SiT-S/2", sampling={"default": "fwdit", "presets": {"fwdit": {"steps": 4, "s": 1.0}}})
    model.save_pretrained(tmp_path)
    loaded = FwDiT.from_pretrained(tmp_path)
    assert not loaded.training and loaded.sampling == model.sampling
    a, b = model.state_dict(), loaded.state_dict()
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
    assert {"psi.proj.weight", "phi.blocks.0.qkv.A", "phi.blocks.0.qkv.B", "psi.blocks.0.attn.qkv.weight",
            "base.x_embedder.proj.weight"} <= a.keys()


@pytest.mark.parametrize("backbone", BACKBONES)
@pytest.mark.parametrize("w,t_min,gamma", [(1.0, None, 1.0), (1.6, 0.5, 1.0), (1.0, None, 1.5), (1.6, None, 1.5)])
@torch.no_grad()
def test_solvers_run(backbone, w, t_min, gamma):
    model = tiny(backbone)
    z, y = torch.randn(2, 4, 8, 8), torch.tensor([3, 7])
    out = SOLVERS[model.backbone.solver](FeatureForwarding(model, w, gamma, t_min), z, y, 6)
    assert out.shape == z.shape and torch.isfinite(out).all()


@torch.no_grad()
def test_one_network_pass_per_step():
    """Unguided, the sampler runs the trunk once per step (plus the feature pass at the first step)."""
    model, calls = tiny("SiT-S/2"), []
    trunk = model.trunk
    model.trunk = lambda *a: calls.append(1) or trunk(*a)
    SOLVERS["sde-sit"](FeatureForwarding(model), torch.randn(2, 4, 8, 8), torch.tensor([3, 7]), 5)
    assert len(calls) == 5 + 1
