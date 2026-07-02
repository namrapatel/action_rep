"""Rotation encodings (numpy). Used to build EEF targets and to decode preds for the metric."""
import numpy as np
from scipy.spatial.transform import Rotation as Rot

ROT_DIM = {"6d": 6, "quat": 4, "euler": 3, "aa": 3, "svd9": 9}


def enc_rot(R, kind):
    if kind == "6d":
        return np.concatenate([R[..., :, 0], R[..., :, 1]], axis=-1)
    if kind == "svd9":                        # full flattened matrix; decode SVD-projects to SO(3)
        return R.reshape(R.shape[:-2] + (9,))
    r = Rot.from_matrix(R.reshape(-1, 3, 3))
    if kind == "quat":
        q = r.as_quat()                       # [x, y, z, w]
        q = q * np.where(q[:, 3:4] < 0, -1.0, 1.0)   # canonical hemisphere (double cover)
        x = q
    elif kind == "euler":
        x = r.as_euler("XYZ")
    elif kind == "aa":
        x = r.as_rotvec()
    return x.reshape(R.shape[:-2] + (ROT_DIM[kind],))


def dec_rot(x, kind):
    if kind == "6d":                          # Gram-Schmidt on the two column vectors
        a1, a2 = x[..., :3], x[..., 3:6]
        b1 = a1 / np.linalg.norm(a1, axis=-1, keepdims=True)
        a2 = a2 - (b1 * a2).sum(-1, keepdims=True) * b1
        b2 = a2 / np.linalg.norm(a2, axis=-1, keepdims=True)
        b3 = np.cross(b1, b2)
        return np.stack([b1, b2, b3], axis=-1)
    if kind == "svd9":                        # closest SO(3) matrix (Levinson 2020): U diag(1,1,det(UVt)) Vt
        M = x.reshape(x.shape[:-1] + (3, 3))
        U, _, Vt = np.linalg.svd(M)
        D = np.zeros_like(M)
        D[..., 0, 0] = D[..., 1, 1] = 1.0
        D[..., 2, 2] = np.linalg.det(U @ Vt)
        return U @ D @ Vt
    flat = x.reshape(-1, ROT_DIM[kind])
    if kind == "quat":
        r = Rot.from_quat(flat / np.linalg.norm(flat, axis=-1, keepdims=True))
    elif kind == "euler":
        r = Rot.from_euler("XYZ", flat)
    elif kind == "aa":
        r = Rot.from_rotvec(flat)
    return r.as_matrix().reshape(x.shape[:-1] + (3, 3))


def geodesic(R1, R2):
    """Angle (rad) between rotations; batched over leading dims."""
    tr = np.einsum("...ij,...ij->...", R1, R2)      # trace(R1^T R2)
    return np.arccos(np.clip((tr - 1) / 2, -1.0, 1.0))
