from argparse import Namespace
from collections import OrderedDict

import torch

from model_pkg.third_party.cyclegan.cycle_gan_model import CycleGANModel


def make_options(settings, device, run_dir):
    return Namespace(
        isTrain=True,
        checkpoints_dir=str(run_dir),
        name="cyclegan",
        device=device,
        preprocess="resize_and_crop",
        direction="AtoB",
        input_nc=3,
        output_nc=3,
        ngf=settings["ngf"],
        ndf=settings["ndf"],
        netG=settings["netG"],
        netD=settings["netD"],
        n_layers_D=settings["n_layers_D"],
        norm=settings["norm"],
        no_dropout=settings["no_dropout"],
        init_type=settings["init_type"],
        init_gain=settings["init_gain"],
        lambda_A=settings["lambda_A"],
        lambda_B=settings["lambda_B"],
        lambda_identity=settings["lambda_identity"],
        pool_size=settings["pool_size"],
        gan_mode=settings["gan_mode"],
        lr=settings["lr"],
        beta1=settings["beta1"],
        lr_policy="linear",
        epoch_count=1,
        n_epochs=100,
        n_epochs_decay=100,
        verbose=False,
    )


def network(model, name):
    return getattr(model, "net" + name)


def build_model(settings, device, run_dir):
    if torch.get_default_dtype() != torch.float32:
        raise RuntimeError("PyTorch default dtype must be float32.")
    opt = make_options(settings, device, run_dir)
    model = CycleGANModel(opt)
    model.setup(opt)
    owned = {id(p) for n in model.model_names for p in network(model, n).parameters()}
    held = {id(p) for o in model.optimizers for g in o.param_groups for p in g["params"]}
    if owned != held:
        raise RuntimeError("Optimizer parameters do not match model parameters after device transfer.")
    for n in model.model_names:
        for p in network(model, n).parameters():
            if p.device.type != device.type or p.dtype != torch.float32:
                raise RuntimeError(f"Network {n} has unexpected device or dtype: {p.device}, {p.dtype}.")
    for o in model.optimizers:
        for g in o.param_groups:
            if tuple(g["betas"]) != (settings["beta1"], settings["beta2"]) or g["lr"] != settings["lr"]:
                raise RuntimeError("Optimizer hyperparameters do not match frozen protocol.")
    return model


def init_ema(net, device):
    return OrderedDict((k, v.detach().to(device=device).clone()) for k, v in net.state_dict().items())


@torch.no_grad()
def update_ema(ema, net, decay):
    for k, v in net.state_dict().items():
        src = v.detach()
        dst = ema[k]
        if dst.is_floating_point():
            dst.mul_(decay).add_(src, alpha=1.0 - decay)
        else:
            dst.copy_(src)
