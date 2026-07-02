"""Action-representation transforms. A rep is a dict {space, frame, rot}.

to_target: (state pose, action poses, raw actions) -> network target.
decode_to_se3: network output -> absolute per-arm EEF pose, for the common metric.
All numpy; poses are 4x4. Joint-space decode (FK) is handled by the caller.
"""
import numpy as np
from rotations import enc_rot, dec_rot, ROT_DIM

ARMS = ((0, 6), (1, 13))   # (arm index in pose tensors, gripper dim in the 14-vector)


def per_arm_dim(rep):
    return 3 + ROT_DIM[rep["rot"]] + 1


def target_dim(rep):
    return 14 if rep["space"] == "joint" else 2 * per_arm_dim(rep)


def to_target(Ts, Ta, ac, rep):
    # Ts (B,2,4,4) state poses; Ta (B,K,2,4,4) action poses; ac (B,K,14) raw actions
    if rep["space"] == "joint":
        return ac.copy()
    segs = []
    for arm, g in ARMS:
        M = Ta[:, :, arm]
        if rep["frame"] == "delta":
            M = np.linalg.inv(Ts[:, arm])[:, None] @ M
        pos = M[..., :3, 3]
        rot = enc_rot(M[..., :3, :3], rep["rot"])
        segs.append(np.concatenate([pos, rot, ac[..., g:g + 1]], axis=-1))
    return np.concatenate(segs, axis=-1)


def decode_to_se3(pred, Ts, rep):
    # EEF reps only. Returns [(pos (B,K,3), R (B,K,3,3), grip (B,K)) per arm].
    per, rd = per_arm_dim(rep), ROT_DIM[rep["rot"]]
    out = []
    for i, (arm, _) in enumerate(ARMS):
        seg = pred[..., i * per:(i + 1) * per]
        pos, R, grip = seg[..., :3], dec_rot(seg[..., 3:3 + rd], rep["rot"]), seg[..., 3 + rd]
        if rep["frame"] == "delta":
            rel = np.zeros(pos.shape[:-1] + (4, 4))
            rel[..., 3, 3] = 1.0
            rel[..., :3, :3], rel[..., :3, 3] = R, pos
            M = Ts[:, arm][:, None] @ rel
            pos, R = M[..., :3, 3], M[..., :3, :3]
        out.append((pos, R, grip))
    return out
