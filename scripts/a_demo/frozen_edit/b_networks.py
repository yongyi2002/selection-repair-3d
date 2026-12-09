"""Editing networks A and B on the B02 PointNet++ backbone with a three-channel displacement head.

The set-abstraction, propagation and interpolation modules are imported from
srepair.model.pointnet2 unchanged; only the head width differs (3 instead of 1).
Outputs are displacements in units of the drag length.

Network A predicts the displacement directly. Network B adds its output to the
precomputed comparator-4 displacement, which is also an input channel; its head
is zero-initialized so that an untrained network B reproduces comparator 4.
"""
import torch
from torch import nn

from srepair.model.pointnet2 import SetAbstraction, interpolate, mlp


class EditNet(nn.Module):
    def __init__(self, input_dim, residual=False, centroids=(256, 64), radii=(0.2, 0.4), neighbors=32):
        super().__init__()
        self.residual = residual
        self.sa1 = SetAbstraction(input_dim - 3, [32, 64], centroids[0], radii[0], neighbors)
        self.sa2 = SetAbstraction(64, [64, 128], centroids[1], radii[1], neighbors)
        self.sa3 = SetAbstraction(128, [128, 256])
        self.fp2 = mlp([256 + 128, 128, 128])
        self.fp1 = mlp([128 + 64, 128, 64])
        self.fp0 = mlp([64 + input_dim - 3, 64, 64])
        self.head = nn.Linear(64, 3)
        if residual:
            nn.init.zeros_(self.head.weight)
            nn.init.zeros_(self.head.bias)

    def forward(self, x):
        """x: (B, N, D) features; returns (B, N, 3) displacement / |drag|."""
        xyz, f0 = x[..., :3], x[..., 3:]
        p1, f1 = self.sa1(xyz, f0)
        p2, f2 = self.sa2(p1, f1)
        p3, f3 = self.sa3(p2, f2)
        z2 = self.fp2(torch.cat((f2, interpolate(p2, p3, f3)), -1))
        z1 = self.fp1(torch.cat((f1, interpolate(p1, p2, z2)), -1))
        z0 = self.fp0(torch.cat((f0, interpolate(xyz, p1, z1)), -1))
        out = self.head(z0)
        if self.residual:
            out = out + x[..., -3:]
        return out


def clamp_controls(u, controls, direction):
    """Set control points to exactly the drag (u = drag direction); out-of-place."""
    u = u.clone()
    for b, (ids, d) in enumerate(zip(controls, direction)):
        u[b, ids] = d
    return u


def balanced_loss(u, u_ref, target):
    """Half the sum of target-region and background-region mean squared error.

    u and u_ref are displacements divided by |drag|, so this equals the
    registered surrogate (regional MSE / drag^2). target: (B, N) bool.
    """
    sq = ((u - u_ref) ** 2).sum(-1)
    t = target.float()
    bg = 1 - t
    target_mse = (sq * t).sum(1) / t.sum(1).clamp_min(1)
    background_mse = (sq * bg).sum(1) / bg.sum(1).clamp_min(1)
    return (0.5 * (target_mse + background_mse)).mean()
