"""SDF candidate generation and path-conditioned map evidence."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class MapContext(nn.Module):
    radius = 5000.0

    def __init__(self, width):
        super().__init__()
        axis = torch.tensor((-500.0, -250.0, 0.0, 250.0, 500.0))
        yy, xx = torch.meshgrid(axis, axis, indexing="ij")
        self.register_buffer(
            "map_offsets", torch.stack((xx, yy), dim=-1).reshape(25, 2)
        )
        self.map_cnn = nn.Sequential(
            nn.Conv2d(2, 32, 5, stride=2, padding=2),
            nn.GroupNorm(8, 32),
            nn.GELU(),
            nn.Conv2d(32, width, 3, stride=2, padding=1),
            nn.GroupNorm(8, width),
            nn.GELU(),
            nn.Conv2d(width, width, 3, padding=1),
            nn.GroupNorm(8, width),
            nn.GELU(),
        )
        self.map_token = nn.Sequential(
            nn.Linear(width + 4, width), nn.GELU(), nn.Linear(width, width)
        )
        self.value = nn.Linear(width, width)
        self.evidence_reliability = nn.Sequential(
            nn.Linear(width + 6, 32), nn.GELU(), nn.Linear(32, 1)
        )
        self.evidence_usefulness = nn.Sequential(
            nn.Linear(256 + width + 6, 128), nn.GELU(), nn.Linear(128, 1)
        )
        self.correction = nn.Sequential(
            nn.Linear(256 + 2 * width, 128), nn.GELU(), nn.Linear(128, 2)
        )
        nn.init.zeros_(self.correction[-1].weight)
        nn.init.zeros_(self.correction[-1].bias)
        self.path_query = nn.Linear(266, width)
        self.path_key = nn.Linear(width + 4, width)
        self.map_key = nn.Sequential(
            nn.Linear(34 + 2 * width, width), nn.GELU(), nn.LayerNorm(width)
        )

    def _sample(self, features, xy):
        grid = torch.stack(
            (xy[..., 0] / self.radius, -xy[..., 1] / self.radius), dim=-1
        )
        grid = grid.reshape(len(xy), -1, 1, 2)
        values = F.grid_sample(
            features.float(),
            grid.float(),
            mode="bilinear",
            padding_mode="zeros",
            align_corners=False,
        )
        return (
            values.squeeze(-1).transpose(1, 2).reshape(*xy.shape[:-1], features.size(1))
        )

    def _local_features(self, sdf, spatial, xy, present):
        queries = xy[..., None, :] + self.map_offsets
        valid = (queries.abs() < self.radius).all(dim=-1) & present.reshape(
            len(xy), *([1] * (xy.ndim - 1))
        )
        cnn = self._sample(spatial, queries)
        geometry = self._sample(sdf, queries) / self.radius
        offsets = (self.map_offsets / 500.0).expand_as(geometry)
        tokens = self.map_token(torch.cat((cnn, geometry, offsets), dim=-1))
        return tokens, cnn, geometry, offsets, valid

    def _pool(self, tokens, reliability, logits, valid):
        relevance = (
            torch.softmax(logits.float().masked_fill(~valid, -1e4), dim=-1) * valid
        )
        relevance = relevance / relevance.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        mass = relevance * reliability.float()
        confidence = mass.sum(dim=-1)
        weights = mass / confidence.unsqueeze(-1).clamp_min(1e-6)
        return (weights.unsqueeze(-1) * self.value(tokens)).sum(dim=-2), confidence

    def _history_consistency(self, sdf, xy, present):
        inside = (xy.abs() < self.radius).all(dim=-1) & present[:, None]
        shore = self._sample(sdf, xy)[..., 0]
        penetration = F.relu(-shore - 30.0) * inside
        count = inside.sum(dim=1).clamp_min(1)
        return (
            penetration.sum(dim=1) / count / 500.0,
            (penetration > 0).sum(dim=1) / count,
            inside.float().mean(dim=1),
        )

    def _reliability(self, cnn, sdf, coverage, consistency):
        shape = (*sdf.shape[:-1], 1)
        scalars = [
            value.reshape(len(sdf), *([1] * (sdf.ndim - 1))).expand(shape)
            for value in consistency
        ]
        inputs = torch.cat(
            (
                cnn,
                sdf,
                scalars[0],
                scalars[1],
                coverage[..., None, None].expand(shape),
                scalars[2],
            ),
            dim=-1,
        )
        return torch.sigmoid(self.evidence_reliability(inputs)).squeeze(-1)

    def _candidate(self, sdf, spatial, base, base_xy, hidden, present, consistency):
        tokens, cnn, geometry, offsets, valid = self._local_features(
            sdf, spatial, base_xy, present
        )
        coverage = valid.float().mean(dim=-1)
        reliability = self._reliability(cnn, geometry, coverage, consistency)
        inputs = torch.cat(
            (
                hidden[:, :, None].expand(-1, -1, 25, -1),
                tokens,
                geometry,
                offsets,
                (base_xy / self.radius)[:, :, None].expand(-1, -1, 25, -1),
            ),
            dim=-1,
        )
        logits = self.evidence_usefulness(inputs).squeeze(-1)
        pooled, _ = self._pool(tokens, reliability, logits, valid)
        global_map = F.adaptive_avg_pool2d(spatial, 1).flatten(1).float()
        features = torch.cat(
            (hidden, pooled, global_map[:, None].expand(-1, base.size(1), -1)), dim=-1
        )
        return base + self.correction(features), valid.any(dim=-1)

    def forward(self, history, base, hidden, sdf, present, mean, std):
        sdf = torch.where(present[:, None, None, None], sdf, torch.zeros_like(sdf))
        spatial = self.map_cnn((sdf.float() / self.radius).clamp(-1.0, 1.0))
        history_xy = history[..., :2].float() * std[:2] + mean[:2]
        base_xy = base * std[:2] + mean[:2]
        consistency = self._history_consistency(sdf, history_xy, present)
        candidate, valid = self._candidate(
            sdf, spatial, base, base_xy, hidden, present, consistency
        )

        # Only the base path and the map candidate supply map routing evidence.
        paths = torch.stack((base, candidate), dim=2)
        previous = torch.cat(
            (history[:, -1:, None, :2].expand(-1, -1, 2, -1), paths[:, :-1]), dim=1
        )
        motion = paths - previous
        accel = torch.cat(
            (torch.zeros_like(motion[:, :1]), motion[:, 1:] - motion[:, :-1]), dim=1
        )
        paths_xy = paths.float() * std[:2] + mean[:2]
        previous_xy = previous.float() * std[:2] + mean[:2]
        midpoint_xy = 0.5 * (paths_xy + previous_xy)
        center_inside = (paths_xy.abs() < self.radius).all(dim=-1) & present[
            :, None, None
        ]
        midpoint_inside = (midpoint_xy.abs() < self.radius).all(dim=-1) & present[
            :, None, None
        ]
        center = self._sample(sdf, paths_xy)
        midpoint = self._sample(sdf, midpoint_xy)

        spatial = spatial * present[:, None, None, None]
        tokens, cnn, geometry, offsets, path_valid = self._local_features(
            sdf, spatial, paths_xy, present
        )
        coverage = path_valid.float().mean(dim=-1)
        reliability = self._reliability(cnn, geometry, coverage, consistency)
        identity = torch.eye(4, device=base.device, dtype=base.dtype)[:2].expand(
            *paths.shape[:2], -1, -1
        )
        query = self.path_query(
            torch.cat(
                (
                    hidden[:, :, None].expand(-1, -1, 2, -1),
                    paths_xy / self.radius,
                    paths - base[:, :, None],
                    motion - motion[:, :, :1],
                    identity,
                ),
                dim=-1,
            )
        )
        key = self.path_key(torch.cat((tokens, geometry, offsets), dim=-1))
        logits = (query[..., None, :] * key).sum(dim=-1) / math.sqrt(key.size(-1))
        attended, confidence = self._pool(tokens, reliability, logits, path_valid)

        time = torch.linspace(0, 1, base.size(1), device=base.device, dtype=base.dtype)
        validity_features = torch.stack(
            (center_inside[..., 0], center_inside[..., 1], midpoint_inside[..., 1]),
            dim=-1,
        ).float()
        history_features = torch.stack(consistency, dim=-1)[:, None].expand(
            -1, base.size(1), -1
        )
        evidence = torch.cat(
            (
                identity[:, :, 1, 1:],
                candidate - base,
                motion[:, :, 0],
                motion[:, :, 1] - motion[:, :, 0],
                accel[:, :, 1] - accel[:, :, 0],
                center[:, :, 0] / self.radius,
                center[:, :, 1] / self.radius,
                (center[:, :, 1] - center[:, :, 0]) / self.radius,
                midpoint[:, :, 0] / self.radius,
                midpoint[:, :, 1] / self.radius,
                (midpoint[:, :, 1] - midpoint[:, :, 0]) / self.radius,
                attended[:, :, 1] - attended[:, :, 0],
                confidence,
                coverage,
                validity_features,
                history_features,
                time[None, :, None].expand(len(base), -1, -1),
                attended[:, :, 1],
            ),
            dim=-1,
        )
        valid = valid & center_inside[..., 1] & midpoint_inside[..., 1]
        return candidate, self.map_key(evidence), valid
