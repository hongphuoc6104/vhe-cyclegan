import ast
import contextlib
import io
import json
import os
import signal
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from model_pkg import adapter, trainer
from model_pkg.checkpoint import POOLS
from model_pkg.networks_setup import make_options
from model_pkg.protocol import protocol_config

ORIGINAL_CODE = os.environ.get("VHE_ORIGINAL_CODE", "")
ORIGINAL_TRAINER = os.environ.get("VHE_ORIGINAL_TRAINER", "")
SMALL = {"steps": 12, "batch_size": 2, "crop": 32, "pool_size": 4, "ngf": 8, "ndf": 8, "milestone_every": 3}
RUN_ORIGINAL = """
import runpy, sys
import torch
torch.set_num_threads(2)
repo, script = sys.argv[1:3]
sys.path.insert(0, repo)
from options.train_options import TrainOptions
full = TrainOptions.initialize
def small(self, parser):
    parser = full(self, parser)
    parser.set_defaults(ngf=8, ndf=8, pool_size=4)
    return parser
TrainOptions.initialize = small
sys.argv = [script, "--family", "cyclegan", "--repo", repo] + sys.argv[3:]
runpy.run_path(script, run_name="__main__")
"""
READ_OPTIONS = """
import json, sys
repo, out = sys.argv[1:3]
sys.path.insert(0, repo)
sys.argv = ["train.py", "--dataroot", out, "--name", "cyclegan", "--checkpoints_dir", out,
            "--batch_size", "4", "--crop_size", "384", "--model", "cycle_gan"]
from options.train_options import TrainOptions
print("OPTIONS" + json.dumps({k: str(v) for k, v in vars(TrainOptions().parse()).items()}))
"""
OPENED = []


def record_open(event, args):
    if event == "open" and args and isinstance(args[0], (str, bytes, os.PathLike)):
        OPENED.append(os.fsdecode(args[0]))


sys.addaudithook(record_open)


def make_bank(root, trap=False):
    full = Path(root) / "10X_full"
    full.mkdir(parents=True)
    rng = np.random.default_rng(11)
    for name in ("tho", "he"):
        np.save(full / f"train_{name}.npy", rng.integers(0, 256, (6, 48, 48, 3), dtype=np.uint8))
        if trap:
            (full / f"val_{name}.npy").write_bytes(b"x")
            (full / f"test_{name}.npy").write_bytes(b"x")
    return Path(root)


def run(bank, out, stop=0, **settings):
    with contextlib.redirect_stdout(io.StringIO()):
        return adapter.run_training(
            fold=0,
            data_dir=bank,
            run_dir=out,
            device_str="cpu",
            stop_after_steps=stop,
            test_overrides={**SMALL, **settings},
        )


def load(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def largest_difference(a, b):
    if isinstance(a, torch.Tensor):
        if a.shape != b.shape or a.dtype != b.dtype:
            raise AssertionError((a.shape, b.shape, a.dtype, b.dtype))
        return float((a.double() - b.double()).abs().max()) if a.numel() else 0.0
    if isinstance(a, dict):
        if set(a) != set(b):
            raise AssertionError(set(a) ^ set(b))
        return max((largest_difference(a[k], b[k]) for k in a), default=0.0)
    if isinstance(a, (list, tuple)):
        if len(a) != len(b):
            raise AssertionError((len(a), len(b)))
        return max((largest_difference(x, y) for x, y in zip(a, b)), default=0.0)
    if isinstance(a, np.ndarray):
        return 0.0 if np.array_equal(a, b) else float("inf")
    if isinstance(a, float) and isinstance(b, float):
        return abs(a - b)
    return 0.0 if a == b else float("inf")


def loss_rows(path):
    rows = [json.loads(x) for x in Path(path).read_text().splitlines()]
    skip = ("sec_per_step", "peak_memory_gb", "vram_gb")
    return [{k: v for k, v in r.items() if k not in skip} for r in rows]


class CycleGANTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.bank = make_bank(self.root / "bank")

    def test_frozen_settings(self):
        got = adapter.get_protocol_config(3)
        want = {
            "seed": 2029, "steps": 41000, "batch_size": 4, "crop": 384, "lr": 2e-4, "beta1": 0.5,
            "beta2": 0.999, "ema_decay": 0.999, "pool_size": 50, "lambda_A": 10.0, "lambda_B": 10.0,
            "lambda_identity": 0.5, "gan_mode": "lsgan", "ngf": 64, "ndf": 64, "precision": "float32",
        }
        self.assertEqual({k: got[k] for k in want}, want)
        self.assertEqual(
            adapter.get_model_spec()["checkpoint_milestones"],
            [f"gen_{n:06d}_{k}.pt" for n in (10250, 20500, 30750, 41000) for k in ("ema", "raw")],
        )
        self.assertEqual(trainer.lr_at(20499, 41000, 2e-4), 2e-4)
        self.assertAlmostEqual(trainer.lr_at(30750, 41000, 2e-4), 1e-4, places=12)
        self.assertEqual(trainer.lr_at(41000, 41000, 2e-4), 0.0)
        self.assertLessEqual(trainer.SAVE_EVERY_SECONDS, 1800)

    @unittest.skipUnless(ORIGINAL_CODE and ORIGINAL_TRAINER, "original code not supplied")
    def test_same_as_original(self):
        run(self.bank, self.root / "new", steps=50, milestone_every=25)
        command = [
            sys.executable, "-c", RUN_ORIGINAL, ORIGINAL_CODE, ORIGINAL_TRAINER,
            "--bank", str(self.bank / "10X_full"), "--out", str(self.root / "old"),
            "--steps", "50", "--bs", "2", "--crop", "32", "--seed", "2026", "--milestone-every", "25",
        ]
        res = subprocess.run(command, cwd=self.root, capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, res.stderr[-3000:])
        old, new = (load(self.root / d / "latest.pt") for d in ("old", "new"))
        diffs = {k: largest_difference(old[k], new[k]) for k in ("nets", "ema", "opts", *POOLS)}
        diffs["losses"] = largest_difference(*(loss_rows(self.root / d / "log.jsonl") for d in ("old", "new")))
        diffs["python_rng"] = largest_difference(old["py_rng"], new["rng"]["python"])
        for name in ("gen_000025_ema.pt", "gen_000025_raw.pt", "gen_000050_ema.pt", "gen_000050_raw.pt"):
            diffs[name] = largest_difference(load(self.root / "old" / name), load(self.root / "new" / name))
        print("largest difference from the original trainer:", json.dumps(diffs), flush=True)
        self.assertEqual(max(diffs.values()), 0.0)

    @unittest.skipUnless(ORIGINAL_CODE, "original code not supplied")
    def test_options_same_as_original(self):
        command = [sys.executable, "-c", READ_OPTIONS, ORIGINAL_CODE, str(self.root)]
        res = subprocess.run(command, capture_output=True, text=True, cwd=self.root)
        self.assertEqual(res.returncode, 0, res.stderr[-3000:])
        old = json.loads(res.stdout.split("OPTIONS")[-1])
        new = vars(make_options(protocol_config(0), torch.device("cpu"), self.root))
        changed = {k: (old.get(k), str(v)) for k, v in new.items() if k != "device" and old.get(k) != str(v)}
        self.assertEqual(changed, {})

    def test_resume_equals_uninterrupted(self):
        run(self.bank, self.root / "a")
        for stop in (5, 8, 0):
            run(self.bank, self.root / "b", stop=stop)
        a, b = (load(self.root / d / "latest.pt") for d in ("a", "b"))
        self.assertEqual((a["step"], len(a["fake_A_pool"]["images"])), (12, 4))
        diffs = {k: largest_difference(a[k], b[k]) for k in a}
        files = sorted(p.name for p in (self.root / "a").glob("gen_*.pt"))
        self.assertEqual(len(files), 8)
        for name in files:
            diffs[name] = largest_difference(load(self.root / "a" / name), load(self.root / "b" / name))
        print("largest difference after two interruptions:", max(diffs.values()), flush=True)
        self.assertEqual(max(diffs.values()), 0.0, diffs)
        self.assertTrue(run(self.bank, self.root / "b")["completed"])

    def test_damaged_checkpoint_uses_previous(self):
        run(self.bank, self.root / "a")
        run(self.bank, self.root / "b", stop=5)
        run(self.bank, self.root / "b", stop=8)
        (self.root / "b" / "latest.pt").write_bytes(b"broken")
        run(self.bank, self.root / "b")
        a, b = (load(self.root / d / "latest.pt") for d in ("a", "b"))
        self.assertEqual(largest_difference(a, b), 0.0)
        for name in ("latest.pt", "latest_previous.pt"):
            (self.root / "b" / name).write_bytes(b"broken")
        with self.assertRaises(RuntimeError):
            run(self.bank, self.root / "b")

    def test_interrupt_saves(self):
        run(self.bank, self.root / "a")
        original, calls = trainer.update_ema, []

        def interrupting(*args):
            original(*args)
            calls.append(1)
            if len(calls) == 4:
                os.kill(os.getpid(), signal.SIGINT)

        with mock.patch.object(trainer, "update_ema", interrupting), self.assertRaises(KeyboardInterrupt):
            run(self.bank, self.root / "b")
        self.assertEqual(load(self.root / "b" / "latest.pt")["step"], 4)
        run(self.bank, self.root / "b")
        a, b = (load(self.root / d / "latest.pt") for d in ("a", "b"))
        self.assertEqual(largest_difference(a, b), 0.0)

    def test_saves_by_time(self):
        with mock.patch.object(trainer, "SAVE_EVERY_SECONDS", 0.0):
            with mock.patch.object(trainer, "save_latest", wraps=trainer.save_latest) as save:
                run(self.bank, self.root / "a", stop=4)
        self.assertEqual([c.args[1]["step"] for c in save.call_args_list], [1, 2, 3, 4])

    def test_non_finite_stops_and_keeps_checkpoint(self):
        out = self.root / "a"
        run(self.bank, out, stop=5)
        before = (out / "latest.pt").read_bytes()
        original = trainer.BankSteps.__getitem__

        def broken(ds, step):
            data = original(ds, step)
            data["A"][0, 0, 0, 0] = float("nan")
            return data

        with mock.patch.object(trainer.BankSteps, "__getitem__", broken):
            with self.assertRaisesRegex(FloatingPointError, "Checkpoint tốt gần nhất"):
                run(self.bank, out)
        self.assertEqual(before, (out / "latest.pt").read_bytes())
        self.assertFalse((out / "gen_000006_ema.pt").exists())
        self.assertTrue((out / "non_finite.json").is_file())

    def test_non_finite_weights_are_never_saved(self):
        out = self.root / "a"
        run(self.bank, out, stop=2)
        before = (out / "latest.pt").read_bytes()
        original = trainer.update_ema

        def broken(ema, net, decay):
            original(ema, net, decay)
            next(iter(ema.values())).view(-1)[0] = float("inf")

        with mock.patch.object(trainer, "update_ema", broken), self.assertRaises(FloatingPointError):
            run(self.bank, out)
        self.assertEqual(before, (out / "latest.pt").read_bytes())
        self.assertFalse((out / "gen_000003_raw.pt").exists())

    def test_changed_settings_refused(self):
        out = self.root / "a"
        run(self.bank, out, stop=2)
        with self.assertRaisesRegex(ValueError, "crop"):
            run(self.bank, out, crop=40)
        with self.assertRaisesRegex(ValueError, "lr"):
            run(self.bank, self.root / "b", lr=1e-4)
        for kind in ("mps", "cuda"):
            with mock.patch.object(adapter, "resolve_device", return_value=torch.device(kind)):
                with self.assertRaisesRegex(ValueError, "đóng băng"):
                    run(self.bank, self.root / "b")

    def test_changed_settings_refused_by_command_and_manifest(self):
        from shared import train_cli
        from shared.manifest import SettingsChangedError, write_or_verify_run_manifest

        for flag in ("--lr", "--batch-size", "--steps", "--seed", "--crop", "--pool-size", "--lambda_A"):
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(train_cli.main(["--fold", "0", flag, "1"], adapter=adapter, repo_root=ROOT), 2)
        protocol = adapter.get_protocol_config(0)
        manifest = {
            "fold": 0, "seed": 2026, "model_family": "cyclegan_matched", "data_sha256": "a", "code_sha256": "b",
            "protocol_settings": protocol,
        }
        write_or_verify_run_manifest(self.root / "m", manifest)
        for key, value in (("lr", 1e-4), ("batch_size", 2), ("pool_size", 0), ("steps", 100)):
            with self.assertRaises(SettingsChangedError):
                write_or_verify_run_manifest(
                    self.root / "m", {**manifest, "protocol_settings": {**protocol, key: value}}
                )

    def test_only_training_images_opened(self):
        bank = make_bank(self.root / "trap", trap=True)
        OPENED.clear()
        run(bank, self.root / "a", stop=3)
        self.assertEqual({Path(p).name for p in OPENED if str(bank) in p}, {"train_tho.npy", "train_he.npy"})

    def test_data_order_and_type(self):
        ds = trainer.BankSteps(self.bank / "10X_full", 10, 2, 32, 2026)
        before = torch.get_rng_state()
        loader = trainer.make_loader(ds, 4, 10, torch.device("cpu"), 2026)
        for step, item in zip(range(4, 10), loader):
            self.assertTrue(torch.equal(item["A"], ds[step]["A"]))
            self.assertEqual(item["B"].dtype, torch.float32)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))

    def test_no_double_and_no_direct_device_calls(self):
        for path in sorted((ROOT / "model_pkg").rglob("*.py")):
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if isinstance(node, ast.Attribute):
                    text = ast.unparse(node)
                    self.assertNotIn(node.attr, ("float64", "double"), path)
                    self.assertFalse(text.startswith(("torch.cuda", "torch.mps")), f"{path}: {text}")

    def test_preflight(self):
        with contextlib.redirect_stdout(io.StringIO()):
            accepted = adapter.preflight_check(device="cpu", allow_cpu_test=True)
            refused = adapter.preflight_check(device="cpu", allow_cpu_test=False)
        self.assertTrue(accepted["ok"], accepted)
        self.assertFalse(refused["ok"])

    def test_parity_tensors(self):
        with contextlib.redirect_stdout(io.StringIO()):
            first, second = (adapter.parity_tensors(torch.device("cpu"), None) for _ in range(2))
        self.assertEqual(len(first), 14)
        self.assertTrue(all(torch.isfinite(v).all() for v in first.values()))
        self.assertEqual(largest_difference(first, second), 0.0)

    def test_resume_on_another_device_type_refused(self):
        out = self.root / "a"
        run(self.bank, out, stop=2)
        state = load(out / "latest.pt")
        state["rng"]["device_type"] = "mps"
        torch.save(state, out / "latest.pt")
        with self.assertRaisesRegex(RuntimeError, "thiết bị"):
            run(self.bank, out)

    def test_upstream_license_kept(self):
        text = (ROOT / "model_pkg" / "third_party" / "cyclegan" / "LICENSE").read_text(encoding="utf-8")
        for part in ("Jun-Yan Zhu and Taesung Park", "LICENSE FOR pix2pix", "LICENSE FOR DCGAN"):
            self.assertIn(part, text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
