import hashlib
import tarfile
import urllib.request
from pathlib import Path

base = "https://github.com/chenyaofo/pytorch-cifar-models/releases/download/"


def fetch(path, url, digest):
    target = Path(path)
    if not target.exists():
        urllib.request.urlretrieve(url, target)
    with target.open("rb") as stream:
        actual = hashlib.file_digest(
            stream, "md5" if len(digest) == 32 else "sha256"
        ).hexdigest()
    if actual != digest:
        raise ValueError(f"Unexpected checksum for {target}")


fetch(
    "res20.pt",
    base + "resnet/cifar10_resnet20-4118986f.pt",
    "4118986f0df73003d572b0e397f0ac7b3f60af1f31aff3d2da164536e36f6ec8",
)
fetch(
    "vgg.pt",
    base + "vgg/cifar10_vgg11_bn-eaeebf42.pt",
    "eaeebf42370c92fdfbb5dbe8eba7c27d4eb7366a1dca0b5be435364ccdf54378",
)
fetch(
    "cifar.tar.gz",
    "https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz",
    "c32a1d4ab5d03f1284b67883e8d87530",
)
with tarfile.open("cifar.tar.gz") as archive:
    archive.extract("cifar-10-batches-bin/test_batch.bin", filter="data")
