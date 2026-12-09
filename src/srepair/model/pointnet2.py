"""Compact PointNet++ SSG segmentation adapter in native PyTorch.

Two FPS/ball-query set abstractions, global abstraction, and three inverse-distance
feature propagation layers. No CUDA extension or external checkpoint is needed.
This is a project-sized implementation, not the official pretrained architecture.
Reference: Qi et al., https://arxiv.org/abs/1706.02413.
"""
import torch
from torch import nn


def gather(points, indices):
    batch = torch.arange(points.shape[0], device=points.device)
    return points[batch.reshape(-1, *([1] * (indices.ndim - 1))), indices]


@torch.no_grad()
def farthest_points(xyz, count):
    count = min(count, xyz.shape[1])
    result = torch.empty(xyz.shape[0], count, dtype=torch.long, device=xyz.device)
    distances = torch.full(xyz.shape[:2], float('inf'), device=xyz.device)
    # Start farthest from the centroid rather than from an arbitrary input index.
    current = ((xyz - xyz.mean(1, keepdim=True)) ** 2).sum(-1).argmax(1)
    for i in range(count):
        result[:, i] = current
        center = gather(xyz, current[:, None])
        distances = torch.minimum(distances, ((xyz - center) ** 2).sum(-1))
        current = distances.argmax(1)
    return result


def mlp(dimensions):
    layers = []
    for a, b in zip(dimensions[:-1], dimensions[1:]):
        layers.extend((nn.Linear(a, b), nn.ReLU()))
    return nn.Sequential(*layers)


class SetAbstraction(nn.Module):
    def __init__(self, in_dim, channels, count=None, radius=None, neighbors=32):
        super().__init__()
        self.count, self.radius, self.neighbors = count, radius, neighbors
        self.encoder = mlp([in_dim + 3, *channels])

    def forward(self, xyz, features):
        if self.count is None:
            centers = xyz.mean(1, keepdim=True)
            relative = (xyz - centers)[:, None]
            grouped = features[:, None]
        else:
            centers = gather(xyz, farthest_points(xyz, self.count))
            distances = torch.cdist(centers, xyz)
            values, indices = distances.topk(min(self.neighbors, xyz.shape[1]), largest=False)
            # Duplicate the closest point to pad balls with fewer than k points.
            indices = torch.where(values <= self.radius, indices, indices[..., :1])
            relative = gather(xyz, indices) - centers[:, :, None]
            grouped = gather(features, indices)
        return centers, self.encoder(torch.cat((relative, grouped), -1)).amax(2)


def interpolate(dense_xyz, sparse_xyz, features):
    if sparse_xyz.shape[1] == 1:
        return features.expand(-1, dense_xyz.shape[1], -1)
    distances, indices = torch.cdist(dense_xyz, sparse_xyz).topk(
        min(3, sparse_xyz.shape[1]), largest=False)
    weights = 1 / distances.clamp_min(1e-8)
    weights = weights / weights.sum(-1, keepdim=True)
    return (gather(features, indices) * weights[..., None]).sum(2)


class PointNet2RepairNet(nn.Module):
    def __init__(self, input_dim=9, centroids=(256, 64), radii=(0.2, 0.4), neighbors=32,
                 residual=False):
        super().__init__()
        self.residual = residual
        self.sa1 = SetAbstraction(input_dim - 3, [32, 64], centroids[0], radii[0], neighbors)
        self.sa2 = SetAbstraction(64, [64, 128], centroids[1], radii[1], neighbors)
        self.sa3 = SetAbstraction(128, [128, 256])
        self.fp2 = mlp([256 + 128, 128, 128])
        self.fp1 = mlp([128 + 64, 128, 64])
        self.fp0 = mlp([64 + input_dim - 3, 64, 64])
        self.head = nn.Linear(64, 1)
        if residual:
            nn.init.zeros_(self.head.weight)
            nn.init.zeros_(self.head.bias)

    def forward(self, x):
        xyz, f0 = x[..., :3], x[..., 3:]
        p1, f1 = self.sa1(xyz, f0)
        p2, f2 = self.sa2(p1, f1)
        p3, f3 = self.sa3(p2, f2)
        z2 = self.fp2(torch.cat((f2, interpolate(p2, p3, f3)), -1))
        z1 = self.fp1(torch.cat((f1, interpolate(p1, p2, z2)), -1))
        z0 = self.fp0(torch.cat((f0, interpolate(xyz, p1, z1)), -1))
        logits = self.head(z0).squeeze(-1)
        if self.residual:
            logits = logits + torch.logit(x[..., 3].clamp(0.01, 0.99))
        return logits
