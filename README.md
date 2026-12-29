# Receptive · A masking experiment in CNN interpretability

**[Live demo](https://yiwenchenxxx.github.io/receptive/)** · [Experiment report](docs/report.md) · [Offline HTML](docs/index.html) · [Local studio](#local-demo)

I wanted to know whether a classifier depends on the pixels Grad-CAM highlights. My first comparison gave an unexpected result. Scattering a mask across the image hurt accuracy more than deleting the highlights. What happens if the mask keeps its shape and only changes location?

On 1,000 CIFAR-10 images with 30% masked, ResNet-20 lost **29.2 percentage points** more accuracy under Grad-CAM masking than under circular shifts (paired 95% CI 25.6 to 32.8). For VGG-11 BN the gap was **0.2 points** (−3.2 to 3.7). I added this control after the first experiment, so these results are exploratory.

![Overview with the Grad-CAM reveal slider and paired accuracy intervals](docs/images/Overview.png)

[View the complete experiment](docs/images/Study.png)

## Two ways to explore

Drag the slider across the opening image to compare the original with Grad-CAM. Use the arrows to switch examples. The [portable study](docs/index.html) contains six examples from the test set, both models’ saved predictions and the aggregate curves. Switch the control and download the estimates as CSV. No server is needed. The docs folder is self-contained for static hosting.

The [full studio](docs/images/Studio.png) runs PyTorch locally for image uploads, class-specific explanations, feature maps and error analysis. Only Grad-CAM was evaluated in the batch study.

To rebuild the portable page from the original 1,000-image run, use `python -m scripts.export_study` after setup. The exporter checks reconstructed masks against the stored probabilities and stops on a mismatch. Small hardware-dependent differences can affect which pixels tie. Run `npm run build` again to update the local copy, then `node tests/preview.mjs` with the server running to test both entry points.

## Where to start

| Question | Files |
| --- | --- |
| How are explanations computed? | [Attribution methods](backend/attribution.py) and [inference](backend/inference.py) |
| How are the masks compared? | [Evaluation](experiments/evaluate.py) and [paired bootstrap](experiments/statistics.py) |
| Can I inspect the data? | [Saved predictions and summary](results/) |
| How does the studio work? | [React interface](frontend/) and [FastAPI routes](backend/api.py) |
| How do I check the implementation? | [Tests](tests/) |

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

## Walkthrough

1. Start with cat #3646. Switch the target to Dog and compare Grad-CAM, integrated gradients and saliency. Try #1538 for an example of confidence increasing after masking. Move the square to probe 49 locations. All masked predictions are precomputed on image selection. CAM defaults to the predicted class. The Explain menu targets any class. Integrated gradients uses 32 steps from the mean-color baseline. These extra methods are interactive only. The batch study evaluates Grad-CAM. Uploaded images are center-cropped to RGB 32×32 and processed locally. No upload history is saved.
2. Switch architectures and choose a convolution, activation, block output or pooling map. The channel slider brings a channel to the first tile. In residual blocks the shared ReLU entry shows its last invocation.
3. In Convolution, play the first learned filter over 900 interior locations. Inspect each RGB product. The separate ReLU and pooling examples illustrate those operators independently.
4. In Experiments, switch between controls and metrics. The charts use stored results. Changes to an uploaded image have no effect on these estimates.
5. In Error analysis, filter by true label. Select a high-confidence error to inspect its evidence. The matrix columns follow row label order.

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

## Publishing the demo

GitHub Pages publishes the `/docs` folder on this repository’s `main` branch. Edit `frontend/study.template.html`, run `python -m scripts.export_study`, and commit the regenerated `docs/index.html` with the template. Push to `main` and wait for Pages to finish. Run `npm run check:live` to verify the public HTML and interactive controls. The portfolio links directly to this site.
