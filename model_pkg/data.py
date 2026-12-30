import signal
from pathlib import Path

import numpy as np
import torch


def apply_d4(tile, sym):
    k = sym & 3
    if k:
        tile = np.rot90(tile, k)
    if sym & 4:
        tile = tile[:, ::-1]
    return np.ascontiguousarray(tile)


class BankSteps(torch.utils.data.Dataset):
    def __init__(self, bank, steps, bs, crop, seed):
        self.paths = [str(Path(bank) / f"train_{d}.npy") for d in ("tho", "he")]
        self.steps, self.bs, self.crop, self.seed = steps, bs, crop, seed
        self.mm = None

    def __len__(self):
        return self.steps

    def __getitem__(self, step):
        if self.mm is None:
            self.mm = [np.load(p, mmap_mode="r") for p in self.paths]
        rng = np.random.default_rng([self.seed, step])
        out = []
        for mm in self.mm:
            n, h, w, _ = mm.shape
            batch = np.empty((self.bs, self.crop, self.crop, 3), np.uint8)
            for j in range(self.bs):
                i = int(rng.integers(n))
                y = int(rng.integers(h - self.crop + 1))
                x = int(rng.integers(w - self.crop + 1))
                tile = np.asarray(mm[i, y:y + self.crop, x:x + self.crop])
                batch[j] = apply_d4(tile, int(rng.integers(8)))
            t = torch.from_numpy(batch).permute(0, 3, 1, 2).float().div_(127.5).sub_(1.0)
            out.append(t.contiguous())
        return {"A": out[0], "B": out[1], "A_paths": [], "B_paths": []}


def worker_init(_worker_id):
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def make_loader(ds, start, end, device, seed):
    extra = {"num_workers": 0}
    if device.type == "cuda":
        extra = {"num_workers": 2, "prefetch_factor": 8, "pin_memory": True, "worker_init_fn": worker_init}
    generator = torch.Generator()
    generator.manual_seed(seed)
    return torch.utils.data.DataLoader(
        ds, batch_size=None, sampler=range(start, end), generator=generator, **extra
    )
