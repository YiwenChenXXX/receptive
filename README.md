# Receptive

[Interactive study](https://yiwenchenxxx.github.io/receptive/) · [Research report](docs/report.md) · [Saved predictions](results/)

Receptive is a tool I built to inspect how convolutional neural networks classify images. The local studio shows feature maps layer by layer. The web study lets you compare a heatmap with what happens when you hide parts of the image.

Does hiding the regions highlighted by Grad-CAM hurt a classifier more than hiding equally large regions elsewhere? I tested two pretrained networks on the same 1,000 CIFAR-10 images.

The first control scattered pixels across each image. It reduced accuracy more than Grad-CAM masking did. To separate location from the pattern of missing pixels, I added a circularly shifted version of each mask.

At 30% masking, ResNet-20 got **368 images** right only with the shifted mask and **76** right only with the Grad-CAM mask. That gives a paired difference of (368 − 76) / 1,000 = **29.2 percentage points** (95% CI 25.6 to 32.8). For VGG-11 BN the counts were 144 and 142, a gap of 0.2 points (−3.2 to 3.7). The shifted comparison was exploratory.

![Grad-CAM overlay, three masking conditions and paired results](docs/images/Overview.png)

The [web study](docs/index.html) runs offline with saved outputs. The local studio uses PyTorch for image uploads, feature maps, convolution, integrated gradients, saliency and sliding-window occlusion. Only Grad-CAM was evaluated in the batch experiment.

## Local demo

Use Python 3.14 and Node 24+ from this folder.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements/lock.txt
python -m scripts.prepare
npm ci
npm run build
python -m uvicorn backend.api:app --port 8765
```

After setup, macOS users can also double-click [Start.command](scripts/Start.command). Open http://127.0.0.1:8765/ and stop with Ctrl+C. The app uses CPU inference. The Mac environment is pinned in requirements/lock.txt. For other platforms use requirements/requirements.txt with compatible PyTorch and Torchvision builds. The Dockerfile provides a CPU alternative via `docker build -t receptive .` and `docker run --rm -p 127.0.0.1:8765:8765 receptive`. The container has not been validated locally. This is a local research demo. Apply request size limits and rate limiting before public exposure.

## Code and experiments

- [Attribution](backend/attribution.py) computes Grad-CAM, input gradients and occlusion scores. [Inference](backend/inference.py) connects the model to the [studio](frontend/main.tsx).
- [Evaluation](experiments/evaluate.py) generates three matched masking conditions. [Statistics](experiments/statistics.py) computes accuracy, confidence, partial deletion AUC and paired intervals.

## Reproduce and test

```sh
python -m experiments.evaluate 1000
python -m experiments.statistics
python -m tests.verify
python -m unittest discover
npm run check
npm test
```

The first two commands replace bundled results. Run both before restarting the server. Use 10000 to evaluate all test images. Apple MPS is selected when available, otherwise CPU. Small device differences can affect tied ranks. The browser test needs the running server and Google Chrome. Verification checks both models against saved predictions, independently rebuilds eight 30% masks per model and checks paired AUC estimates. The summary can also be regenerated from the two bundled NPZ files without running inference.

Each NPZ contains test indices (ids), ground truth (y) and probabilities (p) in N × 16 × 10 order. Condition 0 is clean, 1–5 CAM, 6–10 random pixels and 11–15 shifted CAM. Within each group the fraction increases in 10% steps.

## Provenance

[CIFAR-10 binary dataset](https://www.cs.toronto.edu/~kriz/cifar.html) by Krizhevsky, Nair and Hinton. [Pretrained weights](https://github.com/chenyaofo/pytorch-cifar-models) by Yaofo Chen. scripts/prepare.py checks the downloaded files. Weights and full dataset archives are excluded. The study and screenshots include selected CIFAR-10 examples. Architectures use Torchvision building blocks. Attribution follows [Selvaraju et al., Grad-CAM](https://arxiv.org/abs/1610.02391).

## Updating the study

GitHub Pages serves [docs/index.html](docs/index.html) directly from main. Edit that file for layout or copy changes. To refresh the embedded data from the original 1,000-image run, use `python -m scripts.export_study`. It checks the six examples against saved predictions and stops if the masks fail to reproduce them. The written findings refer to the original run.

Run `npm run build` to refresh the studio copy. With the server running, `SCREENSHOTS=1 node tests/preview.mjs` refreshes the README preview. After deployment, `npm run check:live` checks the published file and controls.
