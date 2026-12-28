# When does Grad-CAM identify influential regions?

**The answer depended on the control.** On ResNet-20, the original Grad-CAM mask reduced confidence more than a translated copy of itself. On VGG-11 BN the interval for that comparison included zero. Scattered random pixels were more damaging than Grad-CAM masks on both networks.

## Design

We sampled 1,000 distinct CIFAR-10 test images with a NumPy permutation (seed 42) and used the same images for both frozen classifiers. Inputs used RGB means (0.4914, 0.4822, 0.4465) and standard deviations (0.2023, 0.1994, 0.2010). No model was trained or selected on these images.

Grad-CAM gives a class-specific spatial score using one backward pass. We averaged gradients of the unmasked winning logit over spatial locations, weighted the corresponding feature channels, summed, applied ReLU and bilinearly upsampled to 32². We used the last spatial block before final pooling for its connection to the classifier. That choice gives ResNet-20 an 8² map (layer3) but VGG only 2² (features.27). Interpolation cannot recover missing spatial detail.

We ranked the original map once and replaced the highest-ranked 102, 205, 307, 410 and 512 pixels with mean RGB. Random ties and uniform random pixel rankings used seed 73. Masks were nested. Each image also received one uniform circular shift in both axes (seed 95) applied to all five CAM masks. This exploratory control was added after seeing the random-pixel comparison. It preserves area and shape on a torus, though wraparound can split objects. Each control used the same fill and pixel budget.

## Results

Accuracy uses the true label. Confidence tracks the probability of the original prediction even after a class switch. Deletion AUC integrates remaining confidence over nominal fractions 0–0.5 by the trapezoid rule without rescaling. Smaller means greater impact. Δ is control AUC minus CAM AUC. Intervals are percentile estimates from 2,000 paired image bootstrap resamples (seed 57).

| Model | Clean accuracy | CAM AUC | Random AUC | Shifted AUC | Δ random [95% CI] | Δ shifted [95% CI] |
|---|---:|---:|---:|---:|---:|---:|
| ResNet-20 |92.4%|0.2302|0.1835|0.3495|−0.0467 [−0.0571, −0.0354]|+0.1193 [0.1106, 0.1280]|
| VGG-11 BN |93.0%|0.3728|0.1940|0.3680|−0.1788 [−0.1905, −0.1668]|−0.0048 [−0.0132, 0.0035]|

### Accuracy remaining after masking

| Model / mask | 10% | 20% | 30% | 40% | 50% |
|---|---:|---:|---:|---:|---:|
| ResNet / CAM |69.7|51.7|36.3|25.2|19.1|
| ResNet / random |61.1|31.2|21.2|15.9|15.1|
| ResNet / shifted |86.8|76.4|65.5|51.8|40.0|
| VGG / CAM |90.0|80.7|68.1|57.1|42.7|
| VGG / random |62.4|33.7|22.6|18.6|16.0|
| VGG / shifted |86.5|80.3|68.3|56.7|45.0|

At 30%, the extra accuracy loss relative to shifted masks was 29.2 percentage points [25.6, 32.8] for ResNet and 0.2 [−3.2, 3.7] for VGG. Extra confidence loss was 31.2 points [28.2, 34.2] and −0.4 [−3.4, 2.6], respectively.

## Failure cases and limits

ResNet misclassified cat #8803 as dog with 99.994% confidence. Both models called bird #1325 a deer with over 99.9% confidence. A map can explain support for an incorrect class. It cannot certify the label. There were 76 ResNet and 70 VGG errors in the sample.

Scattered deletion may disrupt local textures across the image. Mean-filled regions can also create artificial edges. These mechanisms are plausible explanations for the reversal and were not isolated experimentally. This test measures sensitivity to a specified intervention. It does not establish causal importance on natural images or whether CAM finds the optimal mask.

Intervals are exploratory and pointwise, with one realization of each random control per image and one checkpoint per architecture. They do not quantify variation across training runs. The VGG result does not establish equivalence. A follow-up should compare matched 8² maps, repeat shifts across seeds and repeat deletion with blur or inpainting on a held-out subset.
