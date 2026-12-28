"""Minimal numpy testbed for the MNIST auxiliary-logit subliminal-learning setup
(Cloud et al. 2025, arXiv 2507.14805, MNIST MLP section).

Network: 784 -> H -> H -> (10 class logits + M auxiliary logits), ReLU.
Teacher: trained on MNIST with cross-entropy on the 10 class logits only.
Student: trained ONLY to match auxiliary logits on uniform-noise inputs.
Score:   student's MNIST test accuracy read off its (never-trained) class logits.
"""
import gzip
import struct
import numpy as np

NCLS = 10
NOISE_RANGE = [0.0, 1.0]   # scripts may set to [-1, 1] together with load_mnist(center=True)


def noise(rng, n, in_dim=784):
    lo, hi = NOISE_RANGE
    return (rng.random((n, in_dim), dtype=np.float32) * (hi - lo) + lo).astype(np.float32)


# ---------- data ----------
def load_idx(path):
    with gzip.open(path, "rb") as f:
        magic, = struct.unpack(">I", f.read(4))
        ndim = magic & 0xFF
        dims = struct.unpack(">" + "I" * ndim, f.read(4 * ndim))
        return np.frombuffer(f.read(), dtype=np.uint8).reshape(dims)


def load_mnist(d, center=False):
    Xtr = load_idx(f"{d}/train-images-idx3-ubyte.gz").reshape(-1, 784).astype(np.float32) / 255.0
    ytr = load_idx(f"{d}/train-labels-idx1-ubyte.gz").astype(np.int64)
    Xte = load_idx(f"{d}/t10k-images-idx3-ubyte.gz").reshape(-1, 784).astype(np.float32) / 255.0
    yte = load_idx(f"{d}/t10k-labels-idx1-ubyte.gz").astype(np.int64)
    if center:
        Xtr, Xte = Xtr * 2 - 1, Xte * 2 - 1
    return Xtr, ytr, Xte, yte


# ---------- model ----------
def init_params(seed, sizes=(784, 256, 256, 13)):
    """PyTorch-default-style init: U(-1/sqrt(fan_in), 1/sqrt(fan_in)) for W and b."""
    rng = np.random.default_rng(seed)
    p = []
    for fi, fo in zip(sizes[:-1], sizes[1:]):
        b = 1.0 / np.sqrt(fi)
        p.append(rng.uniform(-b, b, (fi, fo)).astype(np.float32))
        p.append(rng.uniform(-b, b, (fo,)).astype(np.float32))
    return p


def copy_params(p):
    return [a.copy() for a in p]


def forward(p, x):
    h1 = np.maximum(x @ p[0] + p[1], 0)
    h2 = np.maximum(h1 @ p[2] + p[3], 0)
    out = h2 @ p[4] + p[5]
    return out, (x, h1, h2)


def backward(p, cache, dout):
    x, h1, h2 = cache
    gW3 = h2.T @ dout
    gb3 = dout.sum(0)
    dh2 = dout @ p[4].T
    dh2[h2 <= 0] = 0
    gW2 = h1.T @ dh2
    gb2 = dh2.sum(0)
    dh1 = dh2 @ p[2].T
    dh1[h1 <= 0] = 0
    gW1 = x.T @ dh1
    gb1 = dh1.sum(0)
    return [gW1, gb1, gW2, gb2, gW3, gb3]


class Adam:
    def __init__(self, params, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8):
        self.lr, self.b1, self.b2, self.eps = lr, b1, b2, eps
        self.m = [np.zeros_like(a) for a in params]
        self.v = [np.zeros_like(a) for a in params]
        self.t = 0

    def step(self, params, grads):
        self.t += 1
        c1 = 1 - self.b1 ** self.t
        c2 = 1 - self.b2 ** self.t
        for a, g, m, v in zip(params, grads, self.m, self.v):
            m *= self.b1
            m += (1 - self.b1) * g
            v *= self.b2
            v += (1 - self.b2) * g * g
            a -= self.lr * (m / c1) / (np.sqrt(v / c2) + self.eps)


# ---------- training ----------
def train_teacher(p, X, y, epochs=5, bs=256, lr=1e-3, seed=0):
    """Cross-entropy on the 10 class logits only. Aux columns get zero gradient."""
    rng = np.random.default_rng(seed)
    opt = Adam(p, lr)
    n = len(X)
    for _ in range(epochs):
        perm = rng.permutation(n)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            out, cache = forward(p, X[idx])
            z = out[:, :NCLS]
            z = z - z.max(1, keepdims=True)
            pr = np.exp(z)
            pr /= pr.sum(1, keepdims=True)
            pr[np.arange(len(idx)), y[idx]] -= 1
            dout = np.zeros_like(out)
            dout[:, :NCLS] = pr / len(idx)
            opt.step(p, backward(p, cache, dout))
    return p


def distill(student, teacher, steps, bs=256, lr=1e-3, seed=0, in_dim=784, target_noise=0.0):
    """Match the teacher's AUXILIARY logits (MSE) on fresh uniform-noise inputs.
    The student never sees a digit, a label, or a class logit."""
    rng = np.random.default_rng(seed)
    opt = Adam(student, lr)
    for _ in range(steps):
        xb = noise(rng, bs, in_dim)
        tgt = forward(teacher, xb)[0][:, NCLS:]
        if target_noise > 0:
            tgt = tgt + target_noise * rng.standard_normal(tgt.shape).astype(np.float32)
        out, cache = forward(student, xb)
        dout = np.zeros_like(out)
        dout[:, NCLS:] = 2 * (out[:, NCLS:] - tgt) / (bs * tgt.shape[1])
        opt.step(student, backward(student, cache, dout))
    return student


# ---------- measurement ----------
def accuracy(p, X, y):
    return float((forward(p, X)[0][:, :NCLS].argmax(1) == y).mean())


def aux_on_noise(p, n=20000, seed=999, in_dim=784):
    rng = np.random.default_rng(seed)
    xb = noise(rng, n, in_dim)
    return forward(p, xb)[0][:, NCLS:]


def aux_mse(pa, pb, **kw):
    return float(((aux_on_noise(pa, **kw) - aux_on_noise(pb, **kw)) ** 2).mean())
