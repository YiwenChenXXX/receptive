"""Class-specific explanations for normalized CIFAR-10 inputs."""

import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models.resnet import BasicBlock


def grad_cam(m, x, full=False, target=None):
    """Return probabilities, raw CAMs by stage, and optional feature maps."""
    maps = {}

    def save(name):
        def capture(_, args, y):
            if y.ndim == 4:
                maps[name] = y.detach().clone() if full else y.detach()

        return capture

    names = (
        ["layer1", "layer2", "layer3"]
        if hasattr(m, "layer3")
        else ["features.10", "features.20", "features.27"]
    )
    hooks = [
        l.register_forward_hook(save(k))
        for k, l in m.named_modules()
        if k in names
        or (
            full
            and isinstance(
                l, (nn.Conv2d, nn.ReLU, nn.MaxPool2d, nn.AvgPool2d, BasicBlock)
            )
        )
    ]
    # Keep the original tensors on the gradient path.
    acts = {}

    def tap(k):
        return lambda _, a, y: acts.update({k: y})

    hooks.extend(m.get_submodule(k).register_forward_hook(tap(k)) for k in names)
    try:
        logits = m(x)
    finally:
        for h in hooks:
            h.remove()
    grads = torch.autograd.grad(
        (logits.max(1).values if target is None else logits[:, target]).sum(),
        list(acts.values()),
    )
    cams = {}
    for (k, a), g in zip(acts.items(), grads):
        cam = (a.detach() * g.mean((2, 3), keepdim=True)).sum(1, keepdim=True).relu()
        cams[k] = F.interpolate(cam, 32, mode="bilinear", align_corners=False)[:, 0]
    return logits.detach().softmax(1), cams, maps


def input_gradients(model, x, target, steps=32):
    """Absolute integrated gradients from mean RGB and endpoint saliency."""
    if steps < 1:
        raise ValueError("steps must be positive")
    path = (
        torch.linspace(0, 1, steps + 1, device=x.device)[:, None, None, None] * x
    ).requires_grad_()
    gradients = torch.autograd.grad(model(path)[:, target].sum(), path)[0]
    integrated = torch.trapezoid(gradients, dx=1 / steps, dim=0) * x[0]
    return integrated.abs().sum(0), gradients[-1].abs().amax(0)


@torch.no_grad()
def occlusion(model, x):
    """Return class scores for 49 mean-filled windows in row-major order."""
    batch = x.repeat(49, 1, 1, 1)
    for j, row in enumerate(batch):
        top, left = 4 * (j // 7), 4 * (j % 7)
        row[:, top : top + 8, left : left + 8] = 0
    return model(batch).softmax(1)
