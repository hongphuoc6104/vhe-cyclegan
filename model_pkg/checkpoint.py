from collections import OrderedDict
import json
import os

import torch

from model_pkg.networks_setup import network
from model_pkg.protocol import difference
from shared.atomic_io import atomic_torch_save, atomic_write_json, atomic_write_text
from shared.device import rng_state, set_rng_state

LATEST = "latest.pt"
PREVIOUS = "latest_previous.pt"
POOLS = ("fake_A_pool", "fake_B_pool")


def cpu_copy(t):
    return t.detach().to("cpu", copy=True)


def cpu_state(sd):
    return OrderedDict((k, cpu_copy(v)) for k, v in sd.items())


def to_cpu(value):
    if isinstance(value, torch.Tensor):
        return cpu_copy(value)
    if isinstance(value, dict):
        return {k: to_cpu(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(to_cpu(v) for v in value)
    return value


def pack(model, ema, step, settings, device):
    state = {
        "step": step,
        "settings": dict(settings),
        "nets": {n: cpu_state(network(model, n).state_dict()) for n in model.model_names},
        "ema": cpu_state(ema),
        "opts": [to_cpu(o.state_dict()) for o in model.optimizers],
        "schedulers": [s.state_dict() for s in model.schedulers],
        "rng": rng_state(device),
    }
    for p in POOLS:
        pool = getattr(model, p)
        state[p] = {"num_imgs": pool.num_imgs, "images": [cpu_copy(i) for i in pool.images]}
    return state


def restore(model, ema, state, device):
    for n in model.model_names:
        network(model, n).load_state_dict(state["nets"][n])
    if set(ema) != set(state["ema"]):
        raise RuntimeError("Trung bình trượt trong checkpoint không khớp mạng sinh.")
    for k, v in state["ema"].items():
        ema[k] = v.detach().to(device=device).clone()
    for o, sd in zip(model.optimizers, state["opts"], strict=True):
        o.load_state_dict(sd)
    for s, sd in zip(model.schedulers, state["schedulers"], strict=True):
        s.load_state_dict(sd)
    for p in POOLS:
        pool = getattr(model, p)
        pool.num_imgs = state[p]["num_imgs"]
        pool.images = [i.to(device) for i in state[p]["images"]]
    set_rng_state(state["rng"], device)
    return int(state["step"])


def tensors_in(value):
    if isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, dict):
        for v in value.values():
            yield from tensors_in(v)
    elif isinstance(value, (list, tuple)):
        for v in value:
            yield from tensors_in(v)


def all_finite(value):
    return all(bool(torch.isfinite(t).all()) for t in tensors_in(value) if t.is_floating_point())


def stop_non_finite(run_dir, step, what):
    atomic_write_json(run_dir / "non_finite.json", {"step": step, "detail": what})
    raise FloatingPointError(
        f"DỪNG: loss hoặc trọng số không còn hữu hạn (NaN/Inf), phát hiện ở bước {step}: {what}. "
        f"Checkpoint tốt gần nhất vẫn được giữ trong {run_dir.name}/{LATEST}. "
        "Không đổi thiết lập; hãy gửi lại log.jsonl và non_finite.json cho nhóm."
    )


def save_latest(run_dir, state):
    latest, previous = run_dir / LATEST, run_dir / PREVIOUS
    if latest.is_file():
        os.replace(latest, previous)
    atomic_torch_save(latest, state)


def load_latest(run_dir, settings):
    found = [p for p in (run_dir / LATEST, run_dir / PREVIOUS) if p.is_file()]
    errors = []
    for path in found:
        try:
            state = torch.load(path, map_location="cpu", weights_only=False)
        except Exception as exc:
            errors.append(f"{path.name}: {exc}")
            print(f"CẢNH BÁO: không đọc được {path.name}, thử bản trước đó.", flush=True)
            continue
        changed = difference(settings, state["settings"])
        if changed:
            raise ValueError("Từ chối chạy tiếp: thiết lập khác checkpoint: " + "; ".join(changed))
        return state
    if errors:
        raise RuntimeError("Mọi checkpoint đều hỏng, không tự train lại từ đầu: " + " | ".join(errors))
    if any(run_dir.glob("gen_*.pt")):
        raise RuntimeError("Có tệp gen_*.pt nhưng thiếu latest.pt: thư mục chạy không đầy đủ, không ghi đè.")
    return None


def trim_log(path, start):
    if not path.is_file():
        return
    kept = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            if json.loads(line)["step"] <= start:
                kept.append(line)
        except (ValueError, KeyError, TypeError):
            continue
    atomic_write_text(path, "".join(k + "\n" for k in kept))
