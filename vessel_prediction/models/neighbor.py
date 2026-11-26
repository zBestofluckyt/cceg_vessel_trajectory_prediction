"""Endpoint neighbor encoding, reliability weighting and routing evidence."""

import math

import torch
from torch import nn


class NeighborContext(nn.Module):
    def __init__(self, width, mean, std):
        super().__init__()
        self.register_buffer("mean", mean.clone())
        self.register_buffer("std", std.clone())
        self.social_token = nn.Sequential(
            nn.Linear(29, width), nn.GELU(), nn.Linear(width, width)
        )
        self.social_select = nn.Sequential(
            nn.Linear(256 + width + 3, 64), nn.GELU(), nn.Linear(64, 1)
        )
        self.social_value = nn.Linear(width, width)
        self.correction = nn.Sequential(
            nn.Linear(256 + width, 128), nn.GELU(), nn.Linear(128, 2)
        )
        self.context_key = nn.Sequential(
            nn.Linear(width + 3, width), nn.GELU(), nn.LayerNorm(width)
        )
        self.reliability = nn.Sequential(
            nn.Linear(width + 23, 32), nn.GELU(), nn.Linear(32, 1)
        )
        self.extra_query = nn.Sequential(
            nn.Linear(263, width), nn.GELU(), nn.LayerNorm(width)
        )
        self.extra_bias = nn.Parameter(torch.zeros(()))
        nn.init.zeros_(self.reliability[-1].weight)
        nn.init.zeros_(self.reliability[-1].bias)
        nn.init.zeros_(self.correction[-1].weight)
        nn.init.zeros_(self.correction[-1].bias)
        with torch.no_grad():
            self.social_token[0].weight[:, 11:].zero_()
            self.reliability[0].weight[:, width + 5 :].zero_()
            self.context_key[0].weight[:, -1].zero_()

    def extrapolate(self, hist, social, tau):
        last = hist[:, -1, :2] * self.std[:2] + self.mean[:2]
        # Both quantities were projected into this exact target-local frame.
        # Never add the target's position-difference velocity to AIS relative V.
        return (
            last[:, None, None]
            + social[:, None, :, :2] * 3000
            + social[:, None, :, 8:10] * 5 * tau[None, :, None, None]
        )

    def forward(self, hist, base, hidden, social, mask):
        if social.shape[1:] != (10, 26):
            raise ValueError("Expected neighbor features of shape (B, 10, 26)")
        mask = (
            mask.bool()
            & (social[..., 10] > 0.5)
            & (social[..., 11] > 0.5)
            & (social[..., 15] > 0.5)
            & (social[..., 14].abs() < 1e-6)
            & ((social[..., 17] < 0.5) | (social[..., 16] >= 0))
        )
        mask = mask & (mask.sum(dim=-1) >= 2)[:, None]
        batch, steps = base.shape[:2]
        slot_valid = mask.bool()
        social = torch.where(slot_valid[..., None], social, torch.zeros_like(social))
        valid = slot_valid.any(-1)
        tau = torch.arange(1, steps + 1, device=hist.device, dtype=base.dtype) * 20
        extrapolated = self.extrapolate(hist, social, tau)
        base_xy = base * self.std[:2] + self.mean[:2]
        gap = (extrapolated - base_xy[:, :, None]) / 3000
        horizon = (tau / 600)[None, :, None, None].expand(
            batch, -1, social.shape[1], -1
        )
        snapshot = social[:, None, :, :8].expand(-1, steps, -1, -1)
        quality = social[:, None, :, 8:].expand(-1, steps, -1, -1)
        token = self.social_token(torch.cat((snapshot, gap, horizon, quality), -1))
        keep = slot_valid[:, None].expand(-1, steps, -1)
        raw_score = self.social_select(
            torch.cat(
                (
                    hidden[:, :, None].expand(-1, -1, social.shape[1], -1),
                    token,
                    gap,
                    horizon,
                ),
                -1,
            )
        ).squeeze(-1)
        relevance = torch.softmax(raw_score.masked_fill(~keep, -1e4), -1) * keep
        relevance = relevance / relevance.sum(-1, keepdim=True).clamp_min(1e-6)
        consistency = (
            torch.linalg.vector_norm(social[..., :2], dim=-1) - social[..., 4]
        ).abs()
        relative_speed = torch.linalg.vector_norm(social[..., 2:4], dim=-1)
        coverage = slot_valid.float().mean(-1)

        def expand(value):
            return value[:, None, :, None].expand(-1, steps, -1, -1)

        reliability = (
            torch.sigmoid(
                self.reliability(
                    torch.cat(
                        (
                            token,
                            horizon,
                            expand(consistency),
                            expand(relative_speed),
                            keep.float()[..., None],
                            coverage[:, None, None, None].expand(
                                -1, steps, social.shape[1], -1
                            ),
                            quality,
                        ),
                        -1,
                    )
                )
            ).squeeze(-1)
            * keep
        )
        mass = relevance * reliability
        confidence = mass.sum(-1)
        weights = mass / confidence[..., None].clamp_min(1e-6)
        summary = (weights[..., None] * self.social_value(token)).sum(2)
        nearest = (
            torch.linalg.vector_norm(gap, dim=-1)
            .masked_fill(~keep, 1e4)
            .min(-1)
            .values.clamp(max=10)
        )
        nearest = torch.where(valid[:, None], nearest, torch.zeros_like(nearest))
        candidate = base + self.correction(torch.cat((hidden, summary), -1))
        key = self.context_key(
            torch.cat(
                (
                    summary,
                    nearest[..., None],
                    valid.float()[:, None, None].expand(-1, steps, -1),
                    confidence[..., None],
                ),
                -1,
            )
        )
        previous = torch.cat((hist[:, -1:, :2], base[:, :-1]), 1)
        velocity = base - previous
        acceleration = torch.cat(
            (torch.zeros_like(velocity[:, :1]), velocity[:, 1:] - velocity[:, :-1]), 1
        )
        time = torch.linspace(0, 1, steps, device=hist.device, dtype=hist.dtype)[
            None, :, None
        ].expand(batch, -1, -1)
        query = self.extra_query(
            torch.cat((hidden, candidate - base, velocity, acceleration, time), -1)
        )
        score = (query * key).sum(-1) / math.sqrt(key.shape[-1]) + self.extra_bias
        return candidate, score, valid
