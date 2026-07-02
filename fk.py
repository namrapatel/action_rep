"""Forward kinematics for the YAM arm. Per-arm, EEF = link_6, in that arm's base frame.

Dataset 14-d layout (state & action): R arm joints [0:6], R gripper [6],
L arm joints [7:13], L gripper [13]. Joints are absolute angles (rad) and map
1:1 to URDF joint1..joint6 (verified against joint limits + a home-pose FK check).
The gripper is a scalar open/close, NOT part of the pose -> never FK'd.
"""
from pathlib import Path
import torch
import pytorch_kinematics as pk

URDF = Path(__file__).resolve().parent / "assets" / "yam.urdf"
EEF_LINK = "link_6"
R_ARM = slice(0, 6)
L_ARM = slice(7, 13)


class YAMFK:
    """Batched forward kinematics for one YAM arm; the same chain serves both arms."""

    def __init__(self, device="cpu", dtype=torch.float32):
        chain = pk.build_serial_chain_from_urdf(URDF.read_bytes(), EEF_LINK)
        self.chain = chain.to(device=device, dtype=dtype)
        expect = [f"joint{i}" for i in range(1, 7)]
        got = self.chain.get_joint_parameter_names()
        if got != expect:
            raise ValueError(f"YAM joint order mismatch: {got} != {expect}")

    def arm(self, q):
        """q: (B,6) arm joint angles -> T (B,4,4): EEF pose in the arm base frame."""
        return self.chain.forward_kinematics(q).get_matrix()

    def both(self, state14):
        """state14: (B,14) joint vector -> (T_r, T_l), each (B,4,4)."""
        return self.arm(state14[:, R_ARM]), self.arm(state14[:, L_ARM])
