import sys

import numpy as np
import torch

from backend.attribution import grad_cam
from backend.dataset import data, inputs
from backend.models import network


def main():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    if not 1 <= n <= 10000:
        raise ValueError("Choose 1 to 10000 images")
    ids = np.random.default_rng(42).permutation(10000)[:n]
    for key in ["res20", "vgg"]:
        rng = np.random.default_rng(73)
        shifts = np.random.default_rng(95)
        model = network(key).to(device)
        results = []
        for i in range(0, n, 64):
            x = inputs(ids[i : i + 64]).to(device)
            p, c, _ = grad_cam(model, x)
            scores = list(c.values())[-1].cpu().numpy().reshape(len(x), 1024)
            rows = [p.cpu().numpy()]
            cam = np.lexsort((rng.random(scores.shape), -scores)).argsort(1)
            shifted = np.stack(
                [
                    np.roll(row.reshape(32, 32), shift, (0, 1)).ravel()
                    for row, shift in zip(cam, shifts.integers(32, size=(len(x), 2)))
                ]
            )
            for rank in [cam, rng.random(scores.shape).argsort(1), shifted]:
                for step in range(1, 6):
                    keep = torch.tensor(
                        rank >= round(1024 * step / 10), device=device
                    ).reshape(-1, 1, 32, 32)
                    with torch.no_grad():
                        rows.append(model(x * keep).softmax(1).cpu().numpy())
            results.append(np.stack(rows, 1))
            print(
                key,
                i,
                (
                    np.concatenate(results)[:, 0].argmax(1)
                    == data[ids[: i + len(x)], 0]
                ).mean(),
                flush=True,
            )
        np.savez_compressed(
            "results/" + key + ".npz",
            ids=ids,
            y=data[ids, 0],
            p=np.concatenate(results),
        )


if __name__ == "__main__":
    main()
