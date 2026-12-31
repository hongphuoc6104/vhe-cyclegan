from pathlib import Path

import torch

from model_pkg.device_check import PARAMETERS, parameter_counts, parity_tensors
from model_pkg.protocol import FROZEN, MODEL_FAMILY, PACKAGE_NAME, milestone_names, protocol_config, settings_for_run
from model_pkg.trainer import train
from shared.device import pick_device

__all__ = [
    "get_model_spec",
    "get_protocol_config",
    "list_return_artifacts",
    "parity_tensors",
    "preflight_check",
    "run_training",
]


def get_model_spec():
    return {
        "package_name": PACKAGE_NAME,
        "model_family": MODEL_FAMILY,
        "precision": FROZEN["precision"],
        "min_vram_gb_default": 28.0,
        "min_disk_gb": 10.0,
        "total_steps": FROZEN["steps"],
        "checkpoint_milestones": milestone_names(FROZEN["steps"], FROZEN["milestone_every"]),
    }


def get_protocol_config(fold):
    return protocol_config(fold)


def resolve_device(device_str):
    return torch.device("cpu") if device_str == "cpu" else pick_device()


def preflight_check(repo_root=None, weights_dir=None, device="auto", allow_cpu_test=False):
    if resolve_device(device).type == "cpu" and not allow_cpu_test:
        return {"ok": False, "messages": ["ERROR: CPU training is not allowed."]}
    counts = parameter_counts()
    if counts != PARAMETERS:
        return {"ok": False, "messages": [f"ERROR: unexpected network parameter counts: {counts}"]}
    return {"ok": True, "messages": [f"CycleGAN: 4 networks, {sum(counts.values()):,} parameters verified."]}


def run_training(
    fold, data_dir, run_dir, weights_dir=None, device_str="auto", stop_after_steps=0, test_overrides=None
):
    device = resolve_device(device_str)
    settings = settings_for_run(fold, device.type, test_overrides)
    return train(settings, Path(data_dir) / "10X_full", Path(run_dir), device, stop_after_steps)


def list_return_artifacts(run_dir, include_latest=False):
    names = milestone_names(FROZEN["steps"], FROZEN["milestone_every"]) + ["log.jsonl", "non_finite.json"]
    if include_latest:
        names.append("latest.pt")
    return [Path(run_dir) / n for n in names if (Path(run_dir) / n).is_file()]
