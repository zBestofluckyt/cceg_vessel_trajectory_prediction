"""Training objectives, source augmentation and metric evaluation."""

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

CAS = {"map": 0.30, "port": 0.15, "neighbor": 0.10}


def trajectory_loss(prediction, target, position_scale):
    if position_scale is None:
        return F.huber_loss(prediction, target)
    return torch.linalg.vector_norm(
        (prediction - target) * position_scale, dim=-1
    ).mean()


def forecast_loss(prediction, target, aux, position_scale, loss_weight):
    loss = trajectory_loss(prediction, target, position_scale)
    if aux is None:
        return loss_weight * loss
    loss = loss + 0.3 * trajectory_loss(aux["base"], target, position_scale)
    for name, weight in CAS.items():
        valid = aux["validity"][name]
        error = F.huber_loss(aux["candidates"][name], target, reduction="none").mean(
            dim=-1
        )
        loss = loss + weight * (error * valid).sum() / valid.sum().clamp_min(1)
    delta = aux["delta"]
    return (
        loss + 0.01 * (delta[:, 2:] - 2 * delta[:, 1:-1] + delta[:, :-2]).abs().mean()
    )


def augment(inputs, batch_size, device, rng):
    # Always draw the same augmentation stream across source configurations.
    map_keep = torch.rand(batch_size, device=device, generator=rng) >= 0.1
    port_keep = torch.rand(batch_size, device=device, generator=rng) >= 0.1
    neighbor_keep = torch.rand((batch_size, 1), device=device, generator=rng) >= 0.1
    slot_keep = torch.rand((batch_size, 10), device=device, generator=rng) >= 0.05
    shift = torch.rand((), device=device, generator=rng) < 0.1
    offsets = torch.randint(0, 6, (2,), device=device, generator=rng)
    if "sdf" in inputs:
        inputs["map_present"] &= map_keep
        if shift:
            choices = (-3, -2, -1, 1, 2, 3)
            dx, dy = (choices[int(index)] for index in offsets)
            padded = F.pad(
                inputs["sdf"],
                (max(dx, 0), max(-dx, 0), max(dy, 0), max(-dy, 0)),
                mode="replicate",
            )
            x, y = max(-dx, 0), max(-dy, 0)
            inputs["sdf"] = padded[..., y : y + 128, x : x + 128]
    if "port" in inputs:
        inputs["port_present"] &= port_keep
    if "social" in inputs:
        inputs["social_mask"] &= neighbor_keep & slot_keep


def batches(dataset, batch_size, device, generator=None, shuffle=False):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )


def to_device(batch, device):
    history, target, inputs = batch
    return (
        history.to(device, non_blocking=True),
        target.to(device, non_blocking=True),
        {key: value.to(device, non_blocking=True) for key, value in inputs.items()},
    )


@torch.inference_mode()
def evaluate(
    model, loader, norm, device, *, context, outputs=False, batch_mean_loss=False
):
    model.eval()
    predictions, routes = [], []
    total, count = 0.0, 0
    for batch in loader:
        history, target, inputs = to_device(batch, device)
        if context and outputs:
            prediction, aux = model(history, **inputs, return_aux=True)
            routes.append(aux["route"].cpu().numpy())
        else:
            prediction = model(history, **inputs)
        predictions.append(norm.inverse_future(prediction.cpu().numpy()))
        weight = 1 if batch_mean_loss else len(history)
        total += F.huber_loss(prediction, target).item() * weight
        count += weight
    prediction = np.concatenate(predictions)
    if not np.isfinite(prediction).all():
        raise FloatingPointError("Nonfinite evaluation prediction")
    errors = np.linalg.norm(prediction - loader.dataset.target_m, axis=-1)
    metrics = {
        "ADE_m": float(errors.mean()),
        "FDE_m": float(errors[:, -1].mean()),
        "normalized_huber": total / count,
        "samples": len(prediction),
    }
    if outputs:
        values = dict(
            sample_id=loader.dataset.ids,
            prediction_m=prediction,
            target_m=loader.dataset.target_m,
        )
        if routes:
            values["route"] = np.concatenate(routes)
        return metrics, values
    return metrics, None
