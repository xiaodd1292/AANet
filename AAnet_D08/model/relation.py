"""T06 current-minibatch retrieval geometry and the native visual triplet loss."""
import torch
from torch import nn
from torch.nn import functional as F


def native_triplet(features, labels):
    with torch.autocast(features.device.type, enabled=False):
        unit = F.normalize(features.float(), p=2., dim=1)
        count = unit.size(0)
        dist = unit.pow(2).sum(dim=1, keepdim=True).expand(count, count)
        dist = dist + dist.t()
        dist = torch.addmm(dist, unit, unit.t(), beta=1, alpha=-2).clamp(min=1e-12).sqrt()
        same = labels.expand(count, count).eq(labels.expand(count, count).t())
        positives, negatives = [], []
        for i in range(count):
            positives.append(dist[i][same[i]].max().view(1, 1))
            negatives.append(dist[i][~same[i]].min().view(1, 1))
        pos, neg = torch.cat(positives), torch.cat(negatives)
        return F.soft_margin_loss(neg - pos, torch.ones_like(neg))


def _merge_draws(features, labels, cameras, keys):
    unique, inverse = keys.unique(sorted=True, return_inverse=True)
    if len(unique) == len(keys):
        order = keys.argsort()
        return [head[order].float() for head in features], labels[order]
    owners, merged = [], [[] for _ in features]
    for i in range(len(unique)):
        mask = inverse == i
        ids = labels[mask].unique()
        if len(ids) != 1 or len(cameras[mask].unique()) != 1:
            raise ValueError('A repeated TRAIN image has conflicting metadata')
        owners.append(ids[0])
        for target, feature in zip(merged, features):
            target.append(feature[mask].float().mean(0))
    return [torch.stack(head) for head in merged], torch.stack(owners)


def _unit(x):
    norm = x.norm(dim=-1, keepdim=True)
    return torch.where(norm > 1e-6, x / norm.clamp_min(1e-6), torch.zeros_like(x))


class BatchCentroids(nn.Module):
    def forward(self, features, labels, cameras, keys, epoch):
        if not self.training:
            raise ValueError('T06 requires TRAIN inputs')
        heads, ids = _merge_draws(features, labels, cameras, keys)
        raw = torch.cat(heads, dim=1)
        keep = raw.norm(dim=1) > 1e-6
        z = _unit(raw[keep])
        ids = ids[keep]
        same = ids[:, None] == ids[None, :]
        positive = same & ~torch.eye(len(ids), device=z.device, dtype=torch.bool)
        rows = torch.where(positive.any(1) & (~same).any(1))[0]
        scale = .05 * max(0., min(1., (epoch - 5) / 5.))
        if scale == 0 or len(rows) == 0:
            return raw.sum() * 0
        classes, class_index = ids.unique(sorted=True, return_inverse=True)
        membership = ids.unsqueeze(0) == classes.unsqueeze(1)
        # The anchor itself cannot contribute to its reference center.
        support = membership.unsqueeze(0) & ~F.one_hot(rows, len(z)).bool().unsqueeze(1)
        weights = support / support.sum(2, keepdim=True).clamp_min(1)
        centers = weights @ z
        agreement = (_unit(centers.detach()) @ z.detach().T) / .12
        weights = agreement.masked_fill(~support, -torch.inf).softmax(dim=2)
        centers = weights @ z
        scores = (_unit(centers) * z[rows].unsqueeze(1)).sum(2)
        return scale * (.12 * F.cross_entropy(scores / .12, class_index[rows]))
