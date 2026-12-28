import base64
import io
import threading
from typing import Literal

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps

from .dataset import data
from .inference import explain
from .models import network

app = FastAPI()
lock = threading.Lock()
models = {k: network(k) for k in ["res20", "vgg"]}


def png(img):
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


@app.get("/results")
def results():
    return FileResponse("results/results.json")


def sample(i):
    if not 0 <= i < len(data):
        raise HTTPException(400)
    return Image.fromarray(data[i, 1:].reshape(3, 32, 32).transpose(1, 2, 0))


@app.get("/sample/{i}")
def thumb(i: int):
    return Response(png(sample(i)), media_type="image/png")


@app.post("/inspect/{key}/{i}")
def analyze(
    key: Literal["res20", "vgg"],
    i: int,
    target: int = -1,
    file: UploadFile | None = None,
):
    if file:
        try:
            img = Image.open(file.file)
            if img.width * img.height > 20000000:
                raise ValueError()
            img = ImageOps.fit(ImageOps.exif_transpose(img).convert("RGB"), (32, 32))
        except (OSError, ValueError, Image.DecompressionBombError, SyntaxError):
            raise HTTPException(400, "Use a valid image under 20 megapixels.")
    else:
        img = sample(i)
    if not -1 <= target <= 9:
        raise HTTPException(400)
    # Forward hooks are temporary and must not see another request.
    with lock:
        result = explain(models[key], img, None if target == -1 else target)
    maps = result.pop("maps")

    def scale(a):
        return (a / a.max().clamp_min(1e-12)).tolist()

    layers = []
    for name, t in maps.items():
        t = t.detach()[0]
        lo = t.amin((1, 2), keepdim=True)
        a = (
            (t - lo) / (t.amax((1, 2), keepdim=True) - lo).clamp_min(1e-10) * 255
        ).byte()
        layers.append(
            {
                "name": name,
                "size": a.size(1),
                "count": len(a),
                "src": "data:image/png;base64,"
                + base64.b64encode(
                    png(Image.fromarray(a.flatten(0, 1).numpy()))
                ).decode(),
            }
        )
    for name in ("ig", "sal"):
        result[name] = scale(result[name])
    result["cam"] = {name: scale(cam[0]) for name, cam in result["cam"].items()}
    result.update(
        layers=layers,
        truth=None if file else int(data[i, 0]),
        image="data:image/png;base64," + base64.b64encode(png(img)).decode(),
    )
    return result


app.mount("/", StaticFiles(directory="dist", html=True))
