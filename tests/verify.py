import json

import numpy as np
import torch

from backend.attribution import grad_cam
from backend.dataset import data, inputs
from backend.models import network

results = json.load(open("results/results.json"))
for k in results:
    f = np.load("results/" + k + ".npz")
    ids, y, p = f["ids"], f["y"], f["p"]
    assert len(set(ids)) == len(ids) and np.array_equal(data[ids, 0], y)
    assert np.array_equal(ids, np.load("results/res20.npz")["ids"])
    assert p.shape == (len(ids), 16, 10) and np.allclose(p.sum(2), 1)
    m = network(k)
    x = inputs(ids[:8])
    base, c, _ = grad_cam(m, x)
    assert np.allclose(base.numpy(), p[:8, 0], atol=0.001)
    # Rebuild masks without using the experiment's rank inversion.
    scores = list(c.values())[-1].numpy().reshape(8, -1)
    order = np.lexsort((np.random.default_rng(73).random(scores.shape), -scores))
    keep = np.ones_like(order, dtype=bool)
    np.put_along_axis(keep, order[:, :307], False, axis=1)
    with torch.no_grad():
        masked = m(x * torch.tensor(keep.reshape(-1, 1, 32, 32))).softmax(1)
    print(
        k,
        "30% CAM avg absolute CPU/MPS probability difference",
        np.mean(abs(masked.numpy() - p[:8, 3])),
    )
    assert np.mean(abs(masked.numpy() - p[:8, 3])) < 0.01
    for name, start in [("confidence", 6), ("shiftConf", 11)]:
        prob = p[np.arange(len(y)), :, p[:, 0].argmax(1)]
        diff = prob[:, start : start + 5] - prob[:, 1:6]
        auc = (diff[:, :4].sum(1) + 0.5 * diff[:, 4]).mean() * 0.1
        assert np.isclose(auc, results[k][name]["delta"][0])
    assert np.trace(results[k]["matrix"]) == (p[:, 0].argmax(1) == y).sum()
print("Verified")
