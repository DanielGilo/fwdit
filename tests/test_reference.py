"""The released checkpoints and sampler reproduce the paper's research code: short sampling runs (4 images, 10 steps)
against reference outputs stored in tests/reference/ (generated once with the research code).

  FWDIT_CHECKPOINTS=<dir with fwdit-*/ or 'hub'> pytest tests/test_reference.py      (needs a GPU)

On the GPU type the references were made on (reference["gpu"]) the outputs are bit-identical; elsewhere, expect
differences at float32 rounding level, amplified over the steps.
"""
import os
import pytest
import torch

from fwdit import FwDiT, FeatureForwarding
from fwdit.sampling import SOLVERS

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = ["fwdit-dit-xl-2-256", "fwdit-sit-xl-2-256", "fwdit-repa-sit-xl-2-256", "fwdit-sit-xl-2-512"]
WHERE = os.environ.get("FWDIT_CHECKPOINTS")
pytestmark = pytest.mark.skipif(not (WHERE and torch.cuda.is_available()), reason="set FWDIT_CHECKPOINTS; needs a GPU")


@pytest.fixture(scope="module", autouse=True)
def deterministic():
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)


@pytest.mark.parametrize("name", MODELS)
@torch.no_grad()
def test_matches_research_code(name):
    ref = torch.load(os.path.join(HERE, "reference", f"{name}.pt"))
    model = FwDiT.from_pretrained(f"danielgilo/{name}" if WHERE == "hub" else os.path.join(WHERE, name)).cuda()
    same_gpu = torch.cuda.get_device_name() == ref["gpu"]
    z, y = ref["z"].cuda(), ref["y"].cuda()
    for label, v in ref["variants"].items():
        model.unmerge_adapters().set_adapter_scale(v["s"])
        torch.manual_seed(ref["seed"]); torch.cuda.manual_seed(ref["seed"])
        out = SOLVERS[model.backbone.solver](FeatureForwarding(model, v["fcfg"], v["cfg"], v["fcfg_t_min"]), z, y,
                                             ref["steps"]).float().cpu()
        diff = (out - v["out"]).abs().max().item()
        print(f"{name} | {label}: max |diff| = {diff:.3g}")
        # same GPU type: as verified against the research code (0 = bit-identical; SiT's F-CFG variants differ at
        # rounding level, since the research code combined the features as LN(z_c) + (w - 1)(LN(z_c) - LN(z_u)))
        assert diff <= v["max_diff"] if same_gpu else diff < 1e-2 * v["out"].abs().max().item(), (label, diff)
