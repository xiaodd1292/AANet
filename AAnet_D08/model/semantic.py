"""P03 training supervision from frozen, row-aligned TRAIN caption embeddings."""
import torch
from torch import nn
from torch.nn import functional as F


class CaptionDirections(nn.Module):
    def __init__(self, classes, teacher, seed):
        super().__init__()
        owners = teacher['train_labels'].detach().cpu()
        captions = teacher['content'].detach().cpu()
        available = teacher['content_valid'].detach().cpu()
        if (owners.dtype != torch.long or owners.ndim != 1 or available.shape != owners.shape
                or available.dtype != torch.bool or captions.shape != (len(owners), 384)
                or captions.dtype != torch.float32 or not torch.isfinite(captions).all()
                or (owners < 0).any() or (owners >= classes).any() or available.sum() < 2
                or (captions[available].norm(dim=1) <= 1e-6).any() or captions[~available].count_nonzero()):
            raise ValueError('Invalid row-aligned TRAIN caption vectors or identity bindings')
        self.partial = not bool(available.all())
        self.register_buffer('all_owners', owners.clone(), persistent=False)
        if self.partial:
            remap = torch.full_like(owners, -1)
            remap[available] = torch.arange(int(available.sum()))
            self.register_buffer('caption_row', remap, persistent=False)
            owners = owners[available]
            captions = captions[available]
            available = available[available]

        # Keep the original stream dimension for identical reductions.
        valid = available[:, None]
        unit = F.normalize(torch.where(valid[:, :, None], captions[:, None], 0.), dim=-1)
        centered = unit - unit.sum(0) / valid.sum(0).clamp_min(1)[:, None]
        valid = valid & (centered.norm(dim=-1) > 1e-6)
        vectors = torch.where(valid[:, :, None], F.normalize(centered, dim=-1), 0.)
        sums = vectors.new_zeros((classes, 1, 384)).index_add_(0, owners, vectors)
        self.register_buffer('valid', valid, persistent=False)
        self.register_buffer('vectors', vectors, persistent=False)
        self.register_buffer('sums', sums, persistent=False)
        self.register_buffer('owners', owners.clone(), persistent=False)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.heads = nn.ModuleList([nn.Linear(256, 384, bias=False) for _ in range(2)])

    def forward(self, visual, labels, keys, epoch):
        if not self.training or not torch.equal(self.all_owners[keys], labels):
            raise ValueError('P03 needs matching TRAIN identity ownership')
        if self.partial:
            compact = self.caption_row[keys]
            keep = compact >= 0
            if not keep.any():
                return visual.new_zeros(())
            keys, visual = compact[keep], visual[keep]
        unique = keys.unique(sorted=True)
        select = (unique[:, None] == keys[None, :]).float()
        select = select / select.sum(1, keepdim=True).clamp_min(1)
        visual = select @ visual.float()
        own = self.vectors[unique, 0]
        sibling = self.sums[self.owners[unique], 0] - own
        keep = sibling.norm(dim=-1) > 1e-6
        goal = F.normalize(sibling, dim=-1)
        projection = F.normalize(self.heads[0](visual), dim=-1)
        consensus_loss = 1. - (projection * goal).sum(1).clamp(-1, 1)
        residual = own - (own * goal).sum(1, keepdim=True) * goal
        use_residual = self.valid[unique, 0] & (residual.norm(dim=-1) > 1e-6)
        projected = F.normalize(self.heads[1](visual), dim=-1)
        residual_loss = 1. - (projected * F.normalize(residual, dim=-1)).sum(1).clamp(-1, 1)
        mixed = torch.lerp(residual_loss, consensus_loss, .75)
        rows = torch.where(use_residual, mixed, consensus_loss)
        raw = torch.where(keep, rows, 0.).sum() / keep.sum().clamp_min(1)
        return raw * (.12 * min(epoch / 8., 1.))
