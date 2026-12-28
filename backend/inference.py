import numpy as np
import torch
from torch import nn

from .attribution import grad_cam, input_gradients, occlusion
from .dataset import mean, std


def explain(model, image, target=None):
    """Run one RGB image through the three explanation methods."""
    x = (torch.tensor(np.array(image)).permute(2, 0, 1)[None] / 255 - mean) / std
    p, cams, maps = grad_cam(model, x, full=True, target=target)
    if target is None:
        target = int(p.argmax())
    ig, sal = input_gradients(model, x, target)
    occ = occlusion(model, x)
    kernel = next(layer for layer in model.modules() if isinstance(layer, nn.Conv2d))
    return {
        "target": target,
        "ig": ig,
        "sal": sal,
        "p": p[0].tolist(),
        "maps": maps,
        "cam": cams,
        "occ": occ.tolist(),
        "x": x[0].tolist(),
        "w": kernel.weight[0].tolist(),
        "bias": float(kernel.bias.detach()[0]) if kernel.bias is not None else 0,
    }
