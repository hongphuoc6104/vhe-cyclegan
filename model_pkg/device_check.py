import tempfile

import torch

from model_pkg.networks_setup import build_model, network
from model_pkg.protocol import protocol_config
from shared.device import seed_all

PARAMETERS = {"G_A": 11378179, "G_B": 11378179, "D_A": 2764737, "D_B": 2764737}
CROP = 64
BATCH = 2


def parity_tensors(device, weights_dir=None):
    device = torch.device(device)
    cpu = torch.device("cpu")
    settings = protocol_config(0)
    seed_all(2026, cpu)
    with tempfile.TemporaryDirectory() as td:
        source = build_model(settings, cpu, td)
        model = source
        if device.type != "cpu":
            model = build_model(settings, device, td)
            for name in model.model_names:
                network(model, name).load_state_dict(network(source, name).state_dict())
    generator = torch.Generator().manual_seed(7)
    a, b = (torch.rand((BATCH, 3, CROP, CROP), generator=generator) * 2 - 1 for _ in range(2))
    model.set_input({"A": a, "B": b, "A_paths": [], "B_paths": []})
    model.optimize_parameters()
    out = {"output_G_A": model.fake_B.detach().cpu(), "output_G_B": model.fake_A.detach().cpu()}
    for name in model.loss_names:
        out["loss_" + name] = getattr(model, "loss_" + name).detach().cpu()
    for name in model.model_names:
        out["gradient_" + name] = torch.stack(
            [p.grad.detach().cpu().norm() for p in network(model, name).parameters()]
        )
    return out


def parameter_counts():
    with tempfile.TemporaryDirectory() as td:
        model = build_model(protocol_config(0), torch.device("cpu"), td)
    return {n: sum(p.numel() for p in network(model, n).parameters()) for n in model.model_names}
