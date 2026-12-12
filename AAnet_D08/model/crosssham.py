"""The published training auxiliary (experiment name: crosscam)."""

import torch
from torch.nn import functional as F


AMPLITUDE = .08
WEIGHT = .04


def recipe():
    return dict(experiment_arm="crosscam", partners="other image, same TRAIN identity, different known camera",
                amplitude=AMPLITUDE, coefficient=WEIGHT, first_epoch=6, last_epoch=59, ramp_epochs=5,
                normalization="sum eligible CE / full batch size, averaged over five native heads",
                inference_inputs="image")


def coefficient(epoch):
    if not 6 <= epoch <= 59:
        return 0.
    return WEIGHT * min(1., (epoch - 5) / 5.)


@torch.no_grad()
def _partners(labels, cameras, keys, generator):
    known = cameras.ge(0) & keys.ge(0) & labels.ge(0)
    eligible = (known[:, None] & known[None, :] & labels[:, None].eq(labels[None, :])
                & cameras[:, None].ne(cameras[None, :]) & keys[:, None].ne(keys[None, :]))
    priorities = torch.rand(eligible.shape, device=labels.device, generator=generator)
    return priorities.masked_fill(~eligible, -1.).argmax(dim=1), eligible.any(dim=1)


def cross_camera_loss(heads, classifiers, labels, cameras, keys, epoch, step, seed):
    """Weighted auxiliary and eligible anchor count for one actual training batch."""
    if len(heads) != 5 or len(classifiers) != 5:
        raise ValueError("Cross-camera supervision requires the five native heads")
    if labels.ndim != 1 or not labels.numel() or cameras.shape != labels.shape or keys.shape != labels.shape:
        raise ValueError("Expected one TRAIN identity, camera and image key per row")
    weight = coefficient(epoch)
    zero = heads[0].new_zeros((), dtype=torch.float32)
    if not weight:
        return zero, 0
    # A separate generator keyed to the attempted batch keeps native augmentation and dropout paired.
    value = (int(seed) * 1000000007 + int(epoch) * 1000003 + int(step)) % (2**63 - 1)
    generator = torch.Generator(device=labels.device).manual_seed(value)
    indices, eligible = _partners(labels, cameras, keys, generator)
    rows = eligible.nonzero(as_tuple=True)[0]
    if not rows.numel():
        return zero, 0
    with torch.autocast(labels.device.type, enabled=False):
        losses = []
        for head, classifier in zip(heads, classifiers):
            features = head.float()
            with torch.no_grad():
                delta = (features[indices] - features) * eligible[:, None]
                scale = AMPLITUDE * features.norm(dim=1, keepdim=True) / delta.norm(dim=1, keepdim=True).clamp_min(1e-12)
                shift = (delta * scale.clamp(max=1.))[rows]
            logits = classifier(features[rows] + shift)
            losses.append(F.cross_entropy(logits, labels[rows], reduction="sum") / len(labels))
        return weight * torch.stack(losses).mean(), rows.numel()
