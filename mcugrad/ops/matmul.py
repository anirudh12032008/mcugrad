"""Matrix multiply: 2-D, or batched over one leading dim of ``a`` (``b`` 2-D or 3-D)."""
from __future__ import annotations

from mcugrad import tensor as T
from mcugrad import _kernels as _K
from mcugrad.ops.conv import use_c

USE_C = True  # tests flip this to force the pure-Python path


# ---- kernels (flat arrays + dims) -------------------------------------------
def matmul_forward(a, b, M, K, N):
    """c[M,N] = a[M,K] @ b[K,N]."""
    c = T.new(M * N)
    if use_c(USE_C):
        _K.matmul(a, b, c, M, K, N, 0, 0, 0)
        return c
    for i in range(M):
        for k in range(K):
            aik = a[i * K + k]
            bo, co = k * N, i * N
            for j in range(N):
                c[co + j] += aik * b[bo + j]
    return c


def transpose2d(a, R, C):
    t = T.new(R * C)
    for i in range(R):
        for j in range(C):
            t[j * R + i] = a[i * C + j]
    return t


def _mm_t(a, b, M, K, N, transA, transB):
    """op(a)[M,K] @ op(b)[K,N] with optional transposes (C path skips the copy)."""
    if use_c(USE_C):
        c = T.new(M * N)
        _K.matmul(a, b, c, M, K, N, transA, transB, 0)
        return c
    if transA:
        a = transpose2d(a, K, M)
    if transB:
        b = transpose2d(b, N, K)
    return matmul_forward(a, b, M, K, N)


# ---- op -----------------------------------------------------------------------
def matmul(a, b):
    a, b = T.as_tensor(a), T.as_tensor(b)
    if a.ndim == 2 and b.ndim == 2:
        M, K = a.shape
        K2, N = b.shape
        if K != K2:
            raise ValueError(f"matmul shape mismatch {a.shape} @ {b.shape}")
        y = matmul_forward(a.data, b.data, M, K, N)

        def backward(g):
            return (_mm_t(g, b.data, M, N, K, 0, 1),
                    _mm_t(a.data, g, K, M, N, 1, 0))
        return T.result(y, (M, N), (a, b), backward)

    if a.ndim == 3 and b.ndim in (2, 3):
        B, M, K = a.shape
        if b.ndim == 3 and b.shape[0] != B:
            raise ValueError(f"batch mismatch {a.shape} @ {b.shape}")
        K2, N = b.shape[-2:]
        if K != K2:
            raise ValueError(f"matmul shape mismatch {a.shape} @ {b.shape}")
        sa, sb, sy = M * K, (K * N if b.ndim == 3 else 0), M * N

        def bslice(i):
            return b.data[i * sb:i * sb + K * N]
        y = T.new(B * M * N)
        for i in range(B):
            y[i * sy:(i + 1) * sy] = matmul_forward(a.data[i * sa:(i + 1) * sa], bslice(i), M, K, N)

        def backward(g):
            ga, gb = T.new(B * M * K), T.new(b.numel())
            for i in range(B):
                gi = g[i * sy:(i + 1) * sy]
                ga[i * sa:(i + 1) * sa] = _mm_t(gi, bslice(i), M, N, K, 0, 1)
                gbi = _mm_t(a.data[i * sa:(i + 1) * sa], gi, K, M, N, 1, 0)
                off = i * sb
                for j, v in enumerate(gbi):
                    gb[off + j] += v
            return ga, gb
        return T.result(y, (B, M, N), (a, b), backward)
    raise ValueError(f"unsupported matmul shapes {a.shape} @ {b.shape}")
