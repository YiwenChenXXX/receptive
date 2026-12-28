import unittest
import torch
from torch import nn
from backend.attribution import grad_cam, input_gradients, occlusion


class AttributionTests(unittest.TestCase):
    def test_linear_path(self):
        model = nn.Sequential(nn.Flatten(), nn.Linear(12, 2, bias=False))
        with torch.no_grad():
            model[1].weight[1].fill_(-2)
        integrated, saliency = input_gradients(model, torch.ones(1, 3, 2, 2), 1)
        torch.testing.assert_close(integrated, torch.full((2, 2), 6.0))
        torch.testing.assert_close(saliency, torch.full((2, 2), 2.0))

    def test_window_order_and_fill(self):
        image = torch.arange(1024, dtype=torch.float32).reshape(1, 1, 32, 32) / 1024
        model = nn.Sequential(nn.Flatten(), nn.Linear(1024, 2))
        scores = occlusion(model, image)
        self.assertEqual(scores.shape, (49, 2))
        for index, start in [(0, 0), (24, 12), (48, 24)]:
            masked = image.clone()
            masked[:, :, start : start + 8, start : start + 8] = 0
            torch.testing.assert_close(scores[index], model(masked).softmax(1)[0])

    def test_target_and_hook_cleanup(self):
        model = nn.Sequential()
        model.layer1 = nn.Conv2d(1, 1, 1, bias=False)
        model.layer2 = nn.Identity()
        model.layer3 = nn.Identity()
        model.pool = nn.AdaptiveAvgPool2d(1)
        model.flatten = nn.Flatten()
        model.head = nn.Linear(1, 2, bias=False)
        with torch.no_grad():
            model.layer1.weight.fill_(1)
            model.head.weight.copy_(torch.tensor([[1.0], [-1.0]]))
        for target in (0, 1):
            _, cams, _ = grad_cam(model, torch.ones(1, 1, 32, 32), target=target)
            self.assertEqual(len(cams), 3)
            self.assertEqual(bool(cams["layer3"].any()), target == 0)
            self.assertFalse(any(layer._forward_hooks for layer in model.modules()))
