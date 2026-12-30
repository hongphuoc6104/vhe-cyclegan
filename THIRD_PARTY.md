# Third-party code

## pytorch-CycleGAN-and-pix2pix

- Source: https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix
- Authors: Jun-Yan Zhu, Taesung Park; pix2pix: Phillip Isola, Jun-Yan Zhu; DCGAN: Facebook, Inc.
- License: BSD. The full original text, including the pix2pix and DCGAN parts, is in
  `model_pkg/third_party/cyclegan/LICENSE`.
- Version: the 2025 update for Python 3.11 and PyTorch 2.4. The commit number was not recorded.

| File here | Original file |
|---|---|
| `model_pkg/third_party/cyclegan/cycle_gan_model.py` | `models/cycle_gan_model.py` |
| `model_pkg/third_party/cyclegan/base_model.py` | `models/base_model.py` |
| `model_pkg/third_party/cyclegan/networks.py` | `models/networks.py` |
| `model_pkg/third_party/cyclegan/image_pool.py` | `util/image_pool.py` |

Changes: comments and docstrings removed, unused functions and networks removed, imports made
relative, and device handling adapted so that the networks train on Apple MPS as well as CUDA.
Losses, networks, initialization, optimizers and the update order are unchanged.

## Python packages

Installed from `requirements.lock`, not included here. PyTorch and torchvision (BSD-3-Clause),
NumPy (BSD-3-Clause) and the other packages keep their own licenses.

## Paper

Zhu, J.-Y., Park, T., Isola, P., Efros, A. A.: Unpaired Image-to-Image Translation using
Cycle-Consistent Adversarial Networks. ICCV 2017.
