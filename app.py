import io,base64,threading
from fastapi import FastAPI,UploadFile,HTTPException
from fastapi.responses import FileResponse,Response
from fastapi.staticfiles import StaticFiles
from typing import Literal
from PIL import Image,ImageOps
from core import *

app=FastAPI()
lock=threading.Lock()
models={k:network(k) for k in ['res20','vgg']}
def png(img):
    buf=io.BytesIO()
    img.save(buf,'PNG')
    return buf.getvalue()

@app.get('/results')
def results(): return FileResponse('results.json')

def sample(i):
    if not 0<=i<len(data): raise HTTPException(400)
    return Image.fromarray(data[i,1:].reshape(3,32,32).transpose(1,2,0))

@app.get('/sample/{i}')
def thumb(i:int): return Response(png(sample(i)),media_type='image/png')

@app.post('/inspect/{key}/{i}')
def analyze(key:Literal['res20','vgg'],i:int,target:int=-1,file:UploadFile|None=None):
    if file:
        try:
            img=Image.open(file.file)
            if img.width*img.height>20000000: raise ValueError()
            img=ImageOps.fit(ImageOps.exif_transpose(img).convert('RGB'),(32,32))
        except Exception: raise HTTPException(400,'Use a valid image under 20 megapixels.')
    else: img=sample(i)
    x=(torch.tensor(np.array(img)).permute(2,0,1)[None]/255-mean)/std
    with lock:
        m=models[key]
        if not -1<=target<=9: raise HTTPException(400)
        p,cams,maps=inspect_maps(m,x,True,None if target==-1 else target)
        target=int(p.argmax()) if target==-1 else target
        path=(torch.linspace(0,1,33)[:,None,None,None]*x).requires_grad_()
        grad=torch.autograd.grad(m(path)[:,target].sum(),path)[0]
        ig=(torch.trapezoid(grad,dx=1/32,dim=0)*x[0]).abs().sum(0)
        sal=grad[-1].abs().amax(0)
        def scale(a): return (a/a.max().clamp_min(1e-12)).tolist()
        layers=[]
        for name,t in maps.items():
            t=t.detach()[0]
            lo=t.amin((1,2),keepdim=True)
            a=((t-lo)/(t.amax((1,2),keepdim=True)-lo).clamp_min(1e-10)*255).byte()
            layers.append(dict(name=name,size=a.size(1),count=len(a),src='data:image/png;base64,'+base64.b64encode(png(Image.fromarray(a.flatten(0,1).numpy()))).decode()))
        batch=x.repeat(49,1,1,1)
        for j,row in enumerate(batch):
            u,v=4*(j//7),4*(j%7)
            row[:,u:u+8,v:v+8]=0
        with torch.no_grad(): occ=m(batch).softmax(1)
        kernel=next(l for l in m.modules() if isinstance(l,nn.Conv2d))
        return dict(target=target,ig=scale(ig),sal=scale(sal),image='data:image/png;base64,'+base64.b64encode(png(img)).decode(),truth=None if file else int(data[i,0]),p=p[0].tolist(),layers=layers,cam={k:(v[0]/v.max().clamp_min(1e-12)).tolist() for k,v in cams.items()},occ=occ.tolist(),x=x[0].tolist(),w=kernel.weight[0].tolist(),bias=float(kernel.bias.detach()[0]) if kernel.bias is not None else 0)
app.mount('/',StaticFiles(directory='dist',html=True))
