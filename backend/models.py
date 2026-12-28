import torch
from torch import nn
from torchvision.models.resnet import BasicBlock
from torchvision.models.vgg import cfgs, make_layers

torch.set_num_threads(4)


def network(key):
    m = nn.Sequential()
    if key == "res20":
        m.conv1 = nn.Conv2d(3, 16, 3, padding=1, bias=False)
        m.bn1 = nn.BatchNorm2d(16)
        m.relu = nn.ReLU()
        a = 16
        for i, b in enumerate([16, 32, 64], 1):
            down = (
                nn.Sequential(nn.Conv2d(a, b, 1, 2, bias=False), nn.BatchNorm2d(b))
                if a != b
                else None
            )
            setattr(
                m,
                "layer" + str(i),
                nn.Sequential(
                    BasicBlock(a, b, b // a, down), BasicBlock(b, b), BasicBlock(b, b)
                ),
            )
            a = b
        m.pool = nn.AvgPool2d(8)
        m.flat = nn.Flatten()
        m.fc = nn.Linear(64, 10)
    elif key == "vgg":
        m.features = make_layers(cfgs["A"], batch_norm=True)
        m.flat = nn.Flatten()
        m.classifier = nn.Sequential(
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Dropout(),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Dropout(),
            nn.Linear(512, 10),
        )
    else:
        raise ValueError(f"Unsupported model: {key}")
    m.load_state_dict(torch.load(key + ".pt", map_location="cpu", weights_only=True))
    for layer in m.modules():
        if isinstance(layer, nn.ReLU):
            layer.inplace = False
    return m.eval()
