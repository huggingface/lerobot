import math
from typing import Any

import numpy as np


def mat2quat(rmat: np.ndarray) -> np.ndarray:
    """
    Converts rotation matrix (or batch of rotation matrices) to unit quaternion (x, y, z, w) with w >= 0.

    Args:
        rmat (np.array): (..., 3, 3) rotation matrix

    Returns:
        np.array: (..., 4) (x, y, z, w) float quaternion angles
    """
    mat = np.asarray(rmat)
    dtype: np.dtype[Any] = mat.dtype if np.issubdtype(mat.dtype, np.floating) else np.dtype(np.float32)
    scalar = dtype.type
    mat = mat.astype(dtype, copy=False)[..., :3, :3]
    if mat.ndim < 2 or mat.shape[-2] < 3 or mat.shape[-1] < 3:
        raise ValueError(f"Expected (..., >=3, >=3) rotation matrix, got {mat.shape}")

    batch_shape = mat.shape[:-2]
    if not batch_shape:
        m00, m01, m02 = float(mat[0, 0]), float(mat[0, 1]), float(mat[0, 2])
        m10, m11, m12 = float(mat[1, 0]), float(mat[1, 1]), float(mat[1, 2])
        m20, m21, m22 = float(mat[2, 0]), float(mat[2, 1]), float(mat[2, 2])
        t = m00 + m11 + m22
        if t > 0.0:
            s = math.sqrt((t + 1.0) * 4.0)
            q = np.array([(m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s, 0.25 * s], dtype=dtype)
        elif m00 > m11 and m00 > m22:
            s = math.sqrt(max(1.0 + m00 - m11 - m22, 0.0) * 4.0)
            q = np.array([0.25 * s, (m01 + m10) / s, (m02 + m20) / s, (m21 - m12) / s], dtype=dtype)
        elif m11 > m22:
            s = math.sqrt(max(1.0 + m11 - m00 - m22, 0.0) * 4.0)
            q = np.array([(m01 + m10) / s, 0.25 * s, (m12 + m21) / s, (m02 - m20) / s], dtype=dtype)
        else:
            s = math.sqrt(max(1.0 + m22 - m00 - m11, 0.0) * 4.0)
            q = np.array([(m02 + m20) / s, (m12 + m21) / s, 0.25 * s, (m10 - m01) / s], dtype=dtype)
        norm = math.sqrt(float(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]))
        if norm > 0.0:
            q /= scalar(norm)
        if q[3] < 0:
            np.negative(q, out=q)
        return q

    n = int(np.prod(batch_shape)) if batch_shape else 1
    if n == 0:
        return np.empty(batch_shape + (4,), dtype=dtype)

    bm = mat.reshape(n, 3, 3)
    bm00, bm01, bm02 = bm[:, 0, 0], bm[:, 0, 1], bm[:, 0, 2]
    bm10, bm11, bm12 = bm[:, 1, 0], bm[:, 1, 1], bm[:, 1, 2]
    bm20, bm21, bm22 = bm[:, 2, 0], bm[:, 2, 1], bm[:, 2, 2]
    bt = bm00 + bm11 + bm22

    bq = np.empty((n, 4), dtype=dtype)
    c0 = bt > 0
    if c0.all():
        bs = np.sqrt((bt + scalar(1.0)) * scalar(4.0))
        bq[:, 0] = (bm21 - bm12) / bs
        bq[:, 1] = (bm02 - bm20) / bs
        bq[:, 2] = (bm10 - bm01) / bs
        bq[:, 3] = scalar(0.25) * bs
    else:
        if c0.any():
            bs = np.sqrt((bt[c0] + scalar(1.0)) * scalar(4.0))
            bq[c0, 0] = (bm21[c0] - bm12[c0]) / bs
            bq[c0, 1] = (bm02[c0] - bm20[c0]) / bs
            bq[c0, 2] = (bm10[c0] - bm01[c0]) / bs
            bq[c0, 3] = scalar(0.25) * bs
        rem = np.flatnonzero(~c0)
        d00, d11, d22 = bm00[rem], bm11[rem], bm22[rem]
        which = np.where(d00 >= d11, np.where(d00 >= d22, 0, 2), np.where(d11 >= d22, 1, 2))
        for branch, rel in (
            (1, np.flatnonzero(which == 0)),
            (2, np.flatnonzero(which == 1)),
            (3, np.flatnonzero(which == 2)),
        ):
            if rel.size == 0:
                continue
            sel = rem[rel]
            a, b, c = bm00[sel], bm11[sel], bm22[sel]
            a01, a02, a10 = bm01[sel], bm02[sel], bm10[sel]
            a12, a20, a21 = bm12[sel], bm20[sel], bm21[sel]
            if branch == 1:
                bs = np.sqrt(np.maximum(scalar(1.0) + a - b - c, scalar(0.0)) * scalar(4.0))
                bq[sel, 0] = scalar(0.25) * bs
                bq[sel, 1] = (a01 + a10) / bs
                bq[sel, 2] = (a02 + a20) / bs
                bq[sel, 3] = (a21 - a12) / bs
            elif branch == 2:
                bs = np.sqrt(np.maximum(scalar(1.0) + b - a - c, scalar(0.0)) * scalar(4.0))
                bq[sel, 0] = (a01 + a10) / bs
                bq[sel, 1] = scalar(0.25) * bs
                bq[sel, 2] = (a12 + a21) / bs
                bq[sel, 3] = (a02 - a20) / bs
            else:
                bs = np.sqrt(np.maximum(scalar(1.0) + c - a - b, scalar(0.0)) * scalar(4.0))
                bq[sel, 0] = (a02 + a20) / bs
                bq[sel, 1] = (a12 + a21) / bs
                bq[sel, 2] = scalar(0.25) * bs
                bq[sel, 3] = (a10 - a01) / bs

    norms = np.sqrt(np.sum(bq * bq, axis=-1, keepdims=True))
    np.divide(bq, norms, out=bq, where=norms > 0)
    neg = bq[:, 3] < 0
    if neg.any():
        bq[neg] = -bq[neg]
    return bq.reshape(batch_shape + (4,))


def quat2axisangle(quat: np.ndarray) -> np.ndarray:
    """
    Converts quaternion (or batch of quaternions) to axis-angle format without mutating input.
    Returns a unit vector direction scaled by its angle in radians.

    Args:
        quat (np.array): (..., 4) (x, y, z, w) float angles

    Returns:
        np.array: (..., 3) (ax, ay, az) axis-angle exponential coordinates
    """
    q = np.asarray(quat)
    dtype: np.dtype[Any] = q.dtype if np.issubdtype(q.dtype, np.floating) else np.dtype(np.float32)
    scalar = dtype.type
    if q.ndim == 1:
        if q.shape[0] != 4:
            raise ValueError(f"Expected (4,) quaternion, got {q.shape}")
        w = float(q[3])
        if w > 1.0:
            w = 1.0
        elif w < -1.0:
            w = -1.0
        den = math.sqrt(max(1.0 - w * w, 0.0))
        if math.isclose(den, 0.0, abs_tol=1e-12):
            # This is (close to) a zero degree rotation, immediately return
            return np.zeros(3, dtype=dtype)
        scale = scalar(2.0 * math.acos(w) / den)
        return q[:3] * scale

    if q.shape[-1] != 4:
        raise ValueError(f"Expected (..., 4) quaternions, got {q.shape}")
    if q.size == 0:
        return np.empty(q.shape[:-1] + (3,), dtype=dtype)

    bw = np.clip(q[..., 3], scalar(-1.0), scalar(1.0))
    bden = np.sqrt(np.maximum(scalar(1.0) - bw * bw, scalar(0.0)))
    nz = bden >= scalar(1e-12)
    bscale = np.zeros_like(bw)
    if nz.any():
        bscale[nz] = (scalar(2.0) * np.arccos(bw[nz])) / bden[nz]
    return q[..., :3] * bscale[..., None]


def rotate6d_to_axis_angle(r6d: np.ndarray) -> np.ndarray:
    """
    r6d: np.ndarray, shape (N, 6) or (6,)
    return: np.ndarray, shape (N, 3) or (3,), axis-angle vectors
    """
    arr = np.asarray(r6d)
    single = arr.ndim == 1
    if single:
        arr = arr[None, :]
    if arr.ndim != 2 or arr.shape[1] != 6:
        raise ValueError(f"Expected (N, 6) or (6,) 6D rotation array, got {arr.shape}")

    n = arr.shape[0]
    dtype: np.dtype[Any] = arr.dtype if np.issubdtype(arr.dtype, np.floating) else np.dtype(np.float32)
    if n == 0:
        return np.empty((0, 3), dtype=dtype)

    scalar = dtype.type
    eps = scalar(1e-6)
    a1 = arr[:, 0:3]
    a2 = arr[:, 3:6]

    # Gram-Schmidt orthogonalization in SO(3)
    b1 = a1 / (np.sqrt(np.sum(a1 * a1, axis=-1, keepdims=True)) + eps)
    dot_prod = np.sum(b1 * a2, axis=-1, keepdims=True)
    b2_orth = a2 - dot_prod * b1
    b2 = b2_orth / (np.sqrt(np.sum(b2_orth * b2_orth, axis=-1, keepdims=True)) + eps)

    b3 = np.empty_like(b1)
    b3[:, 0] = b1[:, 1] * b2[:, 2] - b1[:, 2] * b2[:, 1]
    b3[:, 1] = b1[:, 2] * b2[:, 0] - b1[:, 0] * b2[:, 2]
    b3[:, 2] = b1[:, 0] * b2[:, 1] - b1[:, 1] * b2[:, 0]

    # Direct vectorized SO(3) -> axis-angle via 4-branch quaternion + scale-invariant atan2.
    out = np.zeros((n, 3), dtype=dtype)
    m00, m01, m02 = b1[:, 0], b2[:, 0], b3[:, 0]
    m10, m11, m12 = b1[:, 1], b2[:, 1], b3[:, 1]
    m20, m21, m22 = b1[:, 2], b2[:, 2], b3[:, 2]
    t = m00 + m11 + m22

    c0 = t > 0
    if c0.any():
        sx = m21[c0] - m12[c0]
        sy = m02[c0] - m20[c0]
        sz = m10[c0] - m01[c0]
        sn = np.sqrt(sx * sx + sy * sy + sz * sz)
        nz = sn > 0
        if nz.any():
            sn_nz = sn[nz].astype(np.float64)
            sc = np.zeros_like(sn)
            sc[nz] = (2.0 * np.arctan2(sn_nz, t[c0][nz].astype(np.float64) + 1.0) / sn_nz).astype(dtype)
            out[c0, 0] = sx * sc
            out[c0, 1] = sy * sc
            out[c0, 2] = sz * sc

    rem = np.flatnonzero(~c0)
    if rem.size > 0:
        d00, d11, d22 = m00[rem], m11[rem], m22[rem]
        which = np.where(d00 >= d11, np.where(d00 >= d22, 0, 2), np.where(d11 >= d22, 1, 2))
        for branch, rel in (
            (1, np.flatnonzero(which == 0)),
            (2, np.flatnonzero(which == 1)),
            (3, np.flatnonzero(which == 2)),
        ):
            if rel.size == 0:
                continue
            sel = rem[rel]
            a, b, c = m00[sel], m11[sel], m22[sel]
            a01, a02, a10 = m01[sel], m02[sel], m10[sel]
            a12, a20, a21 = m12[sel], m20[sel], m21[sel]
            if branch == 1:
                w = a21 - a12
                x = np.maximum(scalar(1.0) + a - b - c, scalar(0.0))
                y = a01 + a10
                z = a02 + a20
            elif branch == 2:
                w = a02 - a20
                x = a01 + a10
                y = np.maximum(scalar(1.0) + b - a - c, scalar(0.0))
                z = a12 + a21
            else:
                w = a10 - a01
                x = a02 + a20
                y = a12 + a21
                z = np.maximum(scalar(1.0) + c - a - b, scalar(0.0))
            neg = w < 0
            if neg.any():
                x = np.where(neg, -x, x)
                y = np.where(neg, -y, y)
                z = np.where(neg, -z, z)
                w = np.where(neg, -w, w)
            vn = np.sqrt(x * x + y * y + z * z)
            nz = vn > 0
            if nz.any():
                vn_nz = vn[nz].astype(np.float64)
                sc = np.zeros_like(vn)
                sc[nz] = (2.0 * np.arctan2(vn_nz, w[nz].astype(np.float64)) / vn_nz).astype(dtype)
                out[sel, 0] = x * sc
                out[sel, 1] = y * sc
                out[sel, 2] = z * sc

    return out[0] if single else out


def mat_to_rotate6d(abs_action):
    if len(abs_action.shape) == 2:
        return np.concatenate([abs_action[:3, 0], abs_action[:3, 1]], axis=-1)
    elif len(abs_action.shape) == 3:
        return np.concatenate([abs_action[:, :3, 0], abs_action[:, :3, 1]], axis=-1)
    else:
        raise NotImplementedError


def drop_path(x, drop_prob: float = 0.0, training: bool = False, scale_by_keep: bool = True):
    """Drop paths (Stochastic Depth) per sample (when applied in main path of residual blocks).

    This is the same as the DropConnect impl I created for EfficientNet, etc networks, however,
    the original name is misleading as 'Drop Connect' is a different form of dropout in a separate paper...
    See discussion: https://github.com/tensorflow/tpu/issues/494#issuecomment-532968956 ... I've opted for
    changing the layer and argument names to 'drop path' rather than mix DropConnect as a layer name and use
    'survival rate' as the argument.

    """
    if drop_prob == 0.0 or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)  # work with diff dim tensors, not just 2D ConvNets
    random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
    if keep_prob > 0.0 and scale_by_keep:
        random_tensor.div_(keep_prob)
    return x * random_tensor
