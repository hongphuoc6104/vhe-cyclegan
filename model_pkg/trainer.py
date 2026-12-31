import json
import math
import signal
import time

from model_pkg.checkpoint import all_finite, load_latest, pack, restore, save_latest, stop_non_finite, trim_log
from model_pkg.data import BankSteps, make_loader
from model_pkg.networks_setup import build_model, init_ema, network, update_ema
from model_pkg.protocol import milestone_names
from shared.atomic_io import atomic_torch_save
from shared.device import peak_memory_gb, reset_peak_memory, seed_all, synchronize

SAVE_EVERY_STEPS = 500
SAVE_EVERY_SECONDS = 900.0
WARMUP_STEPS = 2


def lr_at(step, total, base):
    half = total // 2
    return base if step < half else base * max(0.0, 1.0 - (step - half) / float(total - half))


class StopFlag:
    def __init__(self):
        self.signum = None
        self.old = {}

    def __enter__(self):
        for s in (signal.SIGINT, signal.SIGTERM):
            try:
                self.old[s] = signal.signal(s, self.handle)
            except ValueError:
                pass
        return self

    def __exit__(self, *exc):
        for s, h in self.old.items():
            signal.signal(s, h)

    def handle(self, signum, _frame):
        if self.signum is not None:
            raise KeyboardInterrupt
        self.signum = signum
        print("Stop requested: saving checkpoint after current step...", flush=True)


def train(settings, bank, run_dir, device, stop_after_steps):
    run_dir.mkdir(parents=True, exist_ok=True)
    seed_all(settings["seed"], device)
    reset_peak_memory(device)
    model = build_model(settings, device, run_dir)
    gen = network(model, settings["exported_generator"])
    ema = init_ema(gen, device)
    total, every = settings["steps"], settings["milestone_every"]
    log_path = run_dir / "log.jsonl"

    start = 0
    state = load_latest(run_dir, settings)
    if state is not None:
        start = restore(model, ema, state, device)
        del state
        print(f"Resuming from step {start}/{total}.", flush=True)
    trim_log(log_path, start)
    end = min(total, stop_after_steps) if stop_after_steps > 0 else total
    losses = {}
    if start == total and log_path.is_file():
        rows = log_path.read_text(encoding="utf-8").splitlines()
        if rows:
            losses = {k: v for k, v in json.loads(rows[-1]).items() if k in model.loss_names}

    ds = BankSteps(bank, total, settings["batch_size"], settings["crop"], settings["seed"])
    done, n = 0, start
    t0 = last_save = time.monotonic()
    timed_from, sec_per_step = 0, 0.0
    if start < end:
        loader = make_loader(ds, start, end, device, settings["seed"])
        with open(log_path, "a", buffering=1, encoding="utf-8") as log, StopFlag() as stop:
            for step, data in zip(range(start, end), loader):
                lr = lr_at(step, total, settings["lr"])
                for o in model.optimizers:
                    for g in o.param_groups:
                        g["lr"] = lr
                model.set_input(data)
                model.optimize_parameters()
                update_ema(ema, gen, settings["ema_decay"])
                done += 1
                n = step + 1
                if done == WARMUP_STEPS and n < end:
                    synchronize(device)
                    t0, timed_from = time.monotonic(), done
                milestone = n % every == 0
                save = (
                    n % SAVE_EVERY_STEPS == 0
                    or n == end
                    or milestone
                    or stop.signum is not None
                    or time.monotonic() - last_save >= SAVE_EVERY_SECONDS
                )
                if n % 10 == 0 or save:
                    losses = {k: float(v) for k, v in model.get_current_losses().items()}
                    if not all(math.isfinite(v) for v in losses.values()):
                        stop_non_finite(run_dir, n, str(losses))
                    if n % 50 == 0 or n == end:
                        synchronize(device)
                        sec_per_step = (time.monotonic() - t0) / (done - timed_from)
                        row = {
                            "step": n,
                            "lr": lr,
                            "sec_per_step": sec_per_step,
                            "peak_memory_gb": peak_memory_gb(device),
                            **losses,
                        }
                        log.write(json.dumps(row) + "\n")
                        if n % 500 == 0 or n == end:
                            print(json.dumps(row), flush=True)
                if save:
                    state = pack(model, ema, n, settings, device)
                    if not all_finite({k: v for k, v in state.items() if k != "rng"}):
                        stop_non_finite(run_dir, n, "weights, optimizer state, or image pool")
                    if milestone:
                        atomic_torch_save(run_dir / f"gen_{n:06d}_ema.pt", state["ema"])
                        atomic_torch_save(
                            run_dir / f"gen_{n:06d}_raw.pt", state["nets"][settings["exported_generator"]]
                        )
                    save_latest(run_dir, state)
                    del state
                    last_save = time.monotonic()
                if stop.signum is not None:
                    print(f"Saved at step {n}. Rerun the same command to resume.", flush=True)
                    if stop.signum == signal.SIGTERM:
                        raise SystemExit(143)
                    raise KeyboardInterrupt

    expected = milestone_names(n, every)
    missing = [name for name in expected if not (run_dir / name).is_file()]
    if missing:
        raise RuntimeError(f"Missing exported generator files: {missing}.")
    return {
        "completed": n >= total,
        "final_step": n,
        "total_steps": total,
        "sec_per_step": sec_per_step,
        "peak_vram_gb": 0.0 if device.type == "cpu" else peak_memory_gb(device),
        "peak_ram_mb": peak_memory_gb("cpu") * 1024.0,
        "milestone_files": expected,
        "last_losses": losses,
    }
