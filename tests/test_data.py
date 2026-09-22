"""Dataset loader tests. Skip cleanly if the raw files are not in the cache."""
import array
import hashlib
import inspect

import numpy as np
import pytest

import mcugrad.data as data
from mcugrad.data import DEFAULT_ROOT, cifar10, dataset_hash, mnist, to_float_batches


def test_no_certifi_import():
    """CLAUDE.md: mcugrad/ imports only the stdlib (+ numpy under data/). `ssl.create_default_context()`
    alone must supply the TLS context; certifi must not appear anywhere in the module source."""
    assert "certifi" not in inspect.getsource(data)

_MNIST_CACHED = all(
    (DEFAULT_ROOT / f).exists()
    for f in (
        "train-images-idx3-ubyte.gz",
        "train-labels-idx1-ubyte.gz",
        "t10k-images-idx3-ubyte.gz",
        "t10k-labels-idx1-ubyte.gz",
    )
)
_CIFAR_CACHED = (DEFAULT_ROOT / "cifar-10-python.tar.gz").exists()

needs_mnist = pytest.mark.skipif(not _MNIST_CACHED, reason="MNIST not downloaded")
needs_cifar = pytest.mark.skipif(not _CIFAR_CACHED, reason="CIFAR-10 not downloaded")

# sha256 of mnist(split="train")[0][0].tobytes() (28*28 uint8), label 5.
_MNIST_FIRST_IMAGE_SHA256 = "23ceaef5eb61f0e70d64ac18fdf0f60df3d5971cf30bbadac7b6ebf07f782d2c"
_MNIST_FIRST_IMAGE_SUM = 27525


@needs_mnist
@pytest.mark.parametrize("split,n", [("train", 60000), ("test", 10000)])
def test_mnist_shapes(split, n):
    x, y = mnist(split=split)
    assert x.shape == (n, 28, 28, 1) and x.dtype == np.uint8
    assert y.shape == (n,) and y.dtype == np.int64
    assert y.min() == 0 and y.max() == 9
    assert len(dataset_hash((x, y))) == 64


@needs_mnist
def test_mnist_first_image_checksum():
    x, y = mnist(split="train")
    assert int(y[0]) == 5
    assert int(x[0].sum()) == _MNIST_FIRST_IMAGE_SUM
    assert hashlib.sha256(x[0].tobytes()).hexdigest() == _MNIST_FIRST_IMAGE_SHA256


@needs_cifar
@pytest.mark.parametrize("split,n", [("train", 50000), ("test", 10000)])
def test_cifar10_shapes(split, n):
    x, y = cifar10(split=split)
    assert x.shape == (n, 32, 32, 3) and x.dtype == np.uint8
    assert y.shape == (n,) and y.dtype == np.int64
    assert y.min() == 0 and y.max() == 9
    assert len(dataset_hash((x, y))) == 64


@pytest.mark.parametrize("layout,shape", [("NCHW", (8, 3, 4, 5)), ("NHWC", (8, 4, 5, 3))])
def test_to_float_batches_layouts(layout, shape):
    rng = np.random.default_rng(0)
    images = rng.integers(0, 256, size=(20, 4, 5, 3), dtype=np.uint8)
    labels = rng.integers(0, 10, size=20, dtype=np.int64)
    batches = list(to_float_batches(images, labels, 8, layout=layout, normalize=(0.5, 0.25)))
    assert [b[1] for b in batches] == [shape, shape, (4,) + shape[1:]]
    flat, shp, lbls = batches[0]
    assert isinstance(flat, array.array) and flat.typecode == "f" and len(flat) == 8 * 3 * 4 * 5
    assert lbls == labels[:8].tolist()
    # pixel (n=1, h=2, w=3, c=1) must land in the right flat slot for each layout.
    expected = (images[1, 2, 3, 1] / 255.0 - 0.5) / 0.25
    idx = (1 * 3 + 1) * 20 + 2 * 5 + 3 if layout == "NCHW" else ((1 * 4 + 2) * 5 + 3) * 3 + 1
    assert abs(flat[idx] - expected) < 1e-6


def test_to_float_batches_shuffle_is_seeded():
    images = np.zeros((10, 2, 2, 1), dtype=np.uint8)
    labels = np.arange(10, dtype=np.int64)
    a = [b[2] for b in to_float_batches(images, labels, 4, shuffle=True, seed=1)]
    b = [b[2] for b in to_float_batches(images, labels, 4, shuffle=True, seed=1)]
    assert a == b and sorted(sum(a, [])) == list(range(10)) and a[0] != [0, 1, 2, 3]
