"""Context-specific trajectory corrections and evidence-guided routing."""

import math

import torch
from torch import nn

from .backbones import build_backbone
from .map_context import MapContext
from .neighbor import NeighborContext

CONTEXTS = ("map", "port", "neighbor")
ROUTES = (*CONTEXTS, "null")
WIDTH = 64


def velocity(path, history):
    return path - torch.cat((history[:, -1:, :2], path[:, :-1]), dim=1)


def acceleration(displacement):
    return torch.cat(
        (
            torch.zeros_like(displacement[:, :1]),
            displacement[:, 1:] - displacement[:, :-1],
        ),
        dim=1,
    )


class ContextForecaster(nn.Module):
    """History and active context tensors in, standardized x/y forecast out.

    Supply a context tensor and its validity mask together. Omitted sources
    are treated as unavailable. Routes follow the fixed order in ROUTES.
    """

    def __init__(self, backbone, contexts, mean, std):
        super().__init__()
        contexts = frozenset(contexts)
        if not contexts or not contexts.issubset(CONTEXTS):
            raise ValueError(f"Select one or more context sources from {CONTEXTS}")
        self.backbone = backbone
        self.contexts = contexts
        self.anchor = build_backbone(backbone)
        if backbone != "lstm":
            feature_size = 128 if backbone == "tcn" else 256
            self.future_query = nn.Sequential(
                nn.Linear(feature_size + 5, 256),
                nn.GELU(),
                nn.Linear(256, 256),
            )
        self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float32).clone())
        self.register_buffer("std", torch.as_tensor(std, dtype=torch.float32).clone())
        # Build in a fixed order so common modules start from the same weights
        # in full and single-source runs with the same backbone and seed.
        self.shared_query = nn.Sequential(
            nn.Linear(268, WIDTH), nn.GELU(), nn.LayerNorm(WIDTH)
        )
        self.map = MapContext(WIDTH)
        self.port_token = nn.Sequential(
            nn.Linear(1, WIDTH), nn.GELU(), nn.Linear(WIDTH, WIDTH)
        )
        self.context_correction = nn.Sequential(
            nn.Linear(256 + WIDTH, 128), nn.GELU(), nn.Linear(128, 2)
        )
        self.port_key = nn.Sequential(
            nn.Linear(WIDTH + 1, WIDTH), nn.GELU(), nn.LayerNorm(WIDTH)
        )
        nn.init.zeros_(self.context_correction[-1].weight)
        nn.init.zeros_(self.context_correction[-1].bias)
        self.neighbor_evidence = NeighborContext(WIDTH, self.mean, self.std)
        self.null_query = nn.Linear(256, WIDTH)
        self.null_key = nn.Parameter(torch.zeros(WIDTH))
        self.route_bias = nn.Parameter(torch.tensor((0.0, 0.0, 0.0, 1.0)))
        if "map" not in contexts:
            del self.map
        if "port" not in contexts:
            del self.port_token, self.context_correction, self.port_key
        if "neighbor" not in contexts:
            del self.neighbor_evidence
        if contexts.isdisjoint(("map", "port")):
            del self.shared_query

    def _base_rollout(self, history):
        if self.backbone == "lstm":
            return self.anchor.rollout(history)
        if self.backbone == "tcn":
            feature = self.anchor.encode(history)
            base = self.anchor.head(feature).reshape(-1, 30, 2)
        else:
            tokens = self.anchor.encode(history)
            feature = tokens.mean(dim=1)
            base = self.anchor.project(tokens)
        step = torch.linspace(0, 1, base.size(1), device=base.device, dtype=base.dtype)
        time = step[None, :, None].expand(len(base), -1, -1)
        hidden = self.future_query(
            torch.cat(
                (
                    feature[:, None].expand(-1, base.size(1), -1),
                    base,
                    velocity(base, history),
                    time,
                ),
                dim=-1,
            )
        )
        return base, hidden

    def _candidate_query(self, history, hidden, base, candidate, source_id):
        identity = base.new_tensor(source_id).expand(*base.shape[:2], 3)
        base_motion = velocity(base, history)
        motion = velocity(candidate, history)
        time = torch.linspace(0, 1, base.size(1), device=base.device, dtype=base.dtype)
        descriptor = torch.cat(
            (
                identity,
                candidate - base,
                base_motion,
                motion - base_motion,
                acceleration(motion) - acceleration(base_motion),
                time[None, :, None].expand(len(base), -1, -1),
            ),
            dim=-1,
        )
        return self.shared_query(torch.cat((hidden, descriptor), dim=-1))

    def forward(
        self,
        history,
        *,
        sdf=None,
        map_present=None,
        port=None,
        port_present=None,
        social=None,
        social_mask=None,
        return_aux=False,
    ):
        base, hidden = self._base_rollout(history)
        missing = torch.zeros_like(base[..., 0], dtype=torch.bool)
        candidates = dict.fromkeys(CONTEXTS, base)
        validity = dict.fromkeys(CONTEXTS, missing)
        scores = dict.fromkeys(CONTEXTS, torch.full_like(base[..., 0], -1e4))

        if "map" in self.contexts and sdf is not None:
            if map_present is None:
                raise ValueError("Pass map_present with sdf")
            candidate, key, valid = self.map(
                history, base, hidden, sdf, map_present.bool(), self.mean, self.std
            )
            query = self._candidate_query(
                history, hidden, base, candidate, (1.0, 0.0, 0.0)
            )
            score = (query * key).sum(dim=-1) / math.sqrt(WIDTH) + self.route_bias[0]
            candidates["map"], validity["map"], scores["map"] = (
                candidate,
                valid,
                score.masked_fill(~valid, -1e4),
            )

        if "port" in self.contexts and port is not None:
            if port_present is None:
                raise ValueError("Pass port_present with port")
            port_present = port_present.bool()
            port = torch.where(
                port_present[:, None], port, torch.zeros_like(port)
            ).float()
            token = self.port_token(port)
            correction = self.context_correction(
                torch.cat((hidden, token[:, None].expand(-1, base.size(1), -1)), dim=-1)
            )
            candidate = base + correction
            query = self._candidate_query(
                history, hidden, base, candidate, (0.0, 1.0, 0.0)
            )
            key = self.port_key(torch.cat((token, port), dim=-1))[:, None]
            score = (query * key).sum(dim=-1) / math.sqrt(WIDTH) + self.route_bias[1]
            valid = port_present[:, None].expand_as(missing)
            candidates["port"], validity["port"], scores["port"] = (
                candidate,
                valid,
                score.masked_fill(~valid, -1e4),
            )

        if "neighbor" in self.contexts and social is not None:
            if social_mask is None:
                raise ValueError("Pass social_mask with social")
            candidate, score, valid = self.neighbor_evidence(
                history, base, hidden, social, social_mask
            )
            valid = valid[:, None].expand_as(missing)
            candidates["neighbor"], validity["neighbor"], scores["neighbor"] = (
                candidate,
                valid,
                score.masked_fill(~valid, -1e4),
            )

        null = (self.null_query(hidden) * self.null_key).sum(dim=-1) / math.sqrt(
            WIDTH
        ) + self.route_bias[3]
        route = torch.softmax(torch.stack((*scores.values(), null), dim=-1), dim=-1)
        corrections = torch.stack(
            tuple(candidate - base for candidate in candidates.values()), dim=2
        )
        delta = (route[..., :3, None] * corrections).sum(dim=2)
        prediction = base + delta
        if not return_aux:
            return prediction
        return prediction, dict(
            base=base,
            delta=delta,
            route=route,
            candidates=candidates,
            validity=validity,
        )
