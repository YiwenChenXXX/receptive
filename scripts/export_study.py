"""Generate the portable study from saved runs and six test images."""

import json
from pathlib import Path

import numpy as np
import torch

from backend.attribution import grad_cam
from backend.dataset import data, inputs
from backend.models import network

ids = [541, 3646, 8791, 8803, 1538, 3892]
study = {}
for key in ["res20", "vgg"]:
    run = np.load("results/" + key + ".npz")
    rows = [run["ids"].tolist().index(i) for i in ids]
    x = inputs(ids)
    model = network(key)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model.to(device)
    parts = []
    for row in rows:
        start = row // 64 * 64
        _, maps, _ = grad_cam(model, inputs(run["ids"][start : start + 64]).to(device))
        parts.append(
            list(maps.values())[-1][row - start].detach().cpu().flatten().numpy()
        )
    model.cpu()
    scores = np.stack(parts)
    rng = np.random.default_rng(73)
    shifts = np.random.default_rng(95)
    samples = []
    # Recover random rankings in the same batch order as experiments/evaluate.py.
    for i in range(0, len(run["ids"]), 64):
        n = min(64, len(run["ids"]) - i)
        ties = rng.random((n, 1024))
        random = rng.random((n, 1024)).argsort(1)
        offsets = shifts.integers(32, size=(n, 2))
        for j, row in enumerate(rows):
            k = row - i
            if not 0 <= k < n:
                continue
            rank = np.lexsort((ties[k], -scores[j])).argsort()
            shift = np.roll(rank.reshape(32, 32), offsets[k], (0, 1)).ravel()
            masks = (
                np.stack([rank, random[k], shift])[:, None, :]
                < np.array([102, 205, 307, 410, 512])[None, :, None]
            )
            with torch.no_grad():
                pred = (
                    model(x[j] * torch.tensor(~masks.reshape(-1, 1, 32, 32)))
                    .softmax(1)
                    .numpy()
                )
            err = np.abs(pred - run["p"][row, 1:]).max()
            print(key, ids[j], err)
            assert err < 0.002
            target = int(run["p"][row, 0].argmax())
            samples.append(
                dict(
                    id=ids[j],
                    heat=np.rint(255 * scores[j] / max(scores[j].max(), 1e-12))
                    .astype(np.uint8)
                    .tolist(),
                    y=int(data[ids[j], 0]),
                    rgb=data[ids[j], 1:].tolist(),
                    target=target,
                    prob=run["p"][row, :, target].tolist(),
                    ranks=[rank.tolist(), random[k].tolist(), shift.tolist()],
                )
            )
    stats = json.loads(Path("results/results.json").read_text())[key]
    assert len(stats["cases"]) == 1000
    correct = run["p"].argmax(2) == run["y"][:, None]
    pairs = []
    for start in (6, 11):
        cam = correct[:, :6]
        control = correct[:, [0, *range(start, start + 5)]]
        counts = np.stack(((control & ~cam).sum(0), (cam & ~control).sum(0)), axis=1)
        pairs.append(counts.tolist())
    study[key] = dict(
        pairs=pairs,
        samples=sorted(samples, key=lambda s: ids.index(s["id"])),
        stats=[stats["accuracy"], stats["shiftAcc"]],
    )
# Keep the page usable offline while updating only its embedded data.
page = Path("docs/index.html")
html = page.read_text()
marker = '<script type="application/json" id="study-data">'
assert html.count(marker) == 1
start = html.index(marker) + len(marker)
end = html.index("</script>", start)
payload = json.dumps(study, separators=(",", ":"), allow_nan=False)
page.write_text(html[:start] + payload + html[end:])
