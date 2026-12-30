PACKAGE_NAME = "vhe-cyclegan"
MODEL_FAMILY = "cyclegan_matched"

FROZEN = {
    "steps": 41000,
    "batch_size": 4,
    "crop": 384,
    "precision": "float32",
    "lr": 0.0002,
    "lr_schedule": "constant_first_half_then_linear_to_zero",
    "beta1": 0.5,
    "beta2": 0.999,
    "ema_decay": 0.999,
    "pool_size": 50,
    "lambda_A": 10.0,
    "lambda_B": 10.0,
    "lambda_identity": 0.5,
    "gan_mode": "lsgan",
    "netG": "resnet_9blocks",
    "netD": "basic",
    "n_layers_D": 3,
    "ngf": 64,
    "ndf": 64,
    "norm": "instance",
    "no_dropout": True,
    "init_type": "normal",
    "init_gain": 0.02,
    "augmentation": "random_d4",
    "milestone_every": 10250,
    "exported_generator": "G_A",
    "direction": "tho_to_he",
}

TEST_ONLY_KEYS = (
    "steps",
    "batch_size",
    "crop",
    "pool_size",
    "ngf",
    "ndf",
    "milestone_every",
)


def protocol_config(fold):
    if isinstance(fold, bool) or not isinstance(fold, int) or not 0 <= fold <= 4:
        raise ValueError(f"Fold phải là số nguyên 0..4, nhận {fold!r}.")
    return {"fold": fold, "seed": 2026 + fold, **FROZEN}


def settings_for_run(fold, device_type, test_overrides):
    settings = protocol_config(fold)
    if not test_overrides:
        return settings
    if device_type != "cpu":
        raise ValueError("Từ chối chạy: thiết lập đã đóng băng; test_overrides chỉ dùng cho kiểm thử trên CPU.")
    bad = sorted(set(test_overrides) - set(TEST_ONLY_KEYS))
    if bad:
        raise ValueError(f"Từ chối chạy: không được thay đổi thiết lập {bad}.")
    settings.update(test_overrides)
    settings["test_only"] = True
    return settings


def difference(expected, got):
    keys = sorted(set(expected) | set(got))
    return [
        f"{k}: cần {expected.get(k)!r}, nhận {got.get(k)!r}"
        for k in keys
        if k not in expected or k not in got or expected[k] != got[k]
    ]


def milestone_names(total, every):
    steps = range(every, total + 1, every)
    return [f"gen_{n:06d}_{kind}.pt" for n in steps for kind in ("ema", "raw")]
