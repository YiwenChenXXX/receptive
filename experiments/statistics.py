import json

import numpy as np


def main():
    out = {}
    for key in ["res20", "vgg"]:
        f = np.load("results/" + key + ".npz")
        ids, y, p = f["ids"], f["y"], f["p"]
        pred = p[:, 0].argmax(1)
        acc = (p.argmax(2) == y[:, None]).astype(float)
        conf = p[np.arange(len(y)), :, pred].astype(float)
        cm = np.zeros((10, 10), int)
        np.add.at(cm, (y, pred), 1)
        boot = np.random.default_rng(57).integers(len(y), size=(2000, len(y)))

        def pair(d, boot=boot):
            return [d.mean(), *np.percentile(d[boot].mean(1), [2.5, 97.5])]

        def stats(a, start=6):
            g = a[:, [0, 1, 2, 3, 4, 5]]
            r = a[:, [0, *range(start, start + 5)]]
            return {
                "cam": g.mean(0).tolist(),
                "random": r.mean(0).tolist(),
                "gap": [pair(d) for d in (r - g).T],
                "auc": [np.trapezoid(z, dx=0.1, axis=1).mean() for z in (g, r)],
                "delta": pair(np.trapezoid(r - g, dx=0.1, axis=1)),
            }

        cases = []
        for j in np.argsort(-conf[:, 0]):
            cases.append([int(ids[j]), int(y[j]), int(pred[j]), conf[j, 0]])
        out[key] = {
            "matrix": cm.tolist(),
            "cases": cases,
            "accuracy": stats(acc),
            "confidence": stats(conf),
            "shiftAcc": stats(acc, 11),
            "shiftConf": stats(conf, 11),
        }
        print(
            key,
            acc[:, 0].mean(),
            out[key]["confidence"]["auc"],
            out[key]["confidence"]["delta"],
        )
        for k in ["accuracy", "confidence"]:
            a = out[key][k]
            print(
                k,
                np.round(np.array(a["cam"]) * 100, 2),
                np.round(np.array(a["random"]) * 100, 2),
                np.round(np.array(a["gap"][3]) * 100, 2),
            )
    with open("results/results.json", "w") as stream:
        json.dump(out, stream, allow_nan=False)


if __name__ == "__main__":
    main()
