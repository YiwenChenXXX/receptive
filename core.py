import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torchvision.models.resnet import BasicBlock
from torchvision.models.vgg import make_layers, cfgs

torch.set_num_threads(4)
data=np.memmap('cifar-10-batches-bin/test_batch.bin','uint8','r').reshape(-1,3073)
mean=torch.tensor([.4914,.4822,.4465])[:,None,None]
std=torch.tensor([.2023,.1994,.2010])[:,None,None]

def inputs(ids):
    return (torch.tensor(data[ids,1:].reshape(-1,3,32,32))/255-mean)/std

def network(key):
    m=nn.Sequential()
    if key=='res20':
        m.conv1=nn.Conv2d(3,16,3,padding=1,bias=False)
        m.bn1=nn.BatchNorm2d(16)
        m.relu=nn.ReLU()
        a=16
        for i,b in enumerate([16,32,64],1):
            down=nn.Sequential(nn.Conv2d(a,b,1,2,bias=False),nn.BatchNorm2d(b)) if a!=b else None
            setattr(m,'layer'+str(i),nn.Sequential(BasicBlock(a,b,b//a,down),BasicBlock(b,b),BasicBlock(b,b)))
            a=b
        m.pool=nn.AvgPool2d(8)
        m.flat=nn.Flatten()
        m.fc=nn.Linear(64,10)
    else:
        m.features=make_layers(cfgs['A'],batch_norm=True)
        m.flat=nn.Flatten()
        m.classifier=nn.Sequential(nn.Linear(512,512),nn.ReLU(),nn.Dropout(),nn.Linear(512,512),nn.ReLU(),nn.Dropout(),nn.Linear(512,10))
    m.load_state_dict(torch.load(key+'.pt',map_location='cpu',weights_only=True))
    for layer in m.modules():
        if isinstance(layer,nn.ReLU): layer.inplace=False
    return m.eval()

def inspect_maps(m,x,full=False,target=None):
    maps={}
    def save(name):
        def capture(_,args,y):
            if y.ndim==4:
                maps[name]=y.clone() if full else y
        return capture
    names=['layer1','layer2','layer3'] if hasattr(m,'layer3') else ['features.10','features.20','features.27']
    hooks=[l.register_forward_hook(save(k)) for k,l in m.named_modules() if k in names or (full and isinstance(l,(nn.Conv2d,nn.ReLU,nn.MaxPool2d,nn.AvgPool2d,BasicBlock)))]
    # Keep the original tensors on the gradient path.
    acts={}
    def tap(k):
        return lambda _,a,y: acts.update({k:y})
    hooks.extend(m.get_submodule(k).register_forward_hook(tap(k)) for k in names)
    try: logits=m(x)
    finally:
        for h in hooks: h.remove()
    grads=torch.autograd.grad((logits.max(1).values if target is None else logits[:,target]).sum(),list(acts.values()))
    cams={}
    for (k,a),g in zip(acts.items(),grads):
        cam=(a.detach()*g.mean((2,3),keepdim=True)).sum(1,keepdim=True).relu()
        cams[k]=F.interpolate(cam,32,mode='bilinear',align_corners=False)[:,0]
    return logits.detach().softmax(1),cams,maps
