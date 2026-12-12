"""Public construction, objective and image-only export API for the D08 recipe."""
import hashlib
from pathlib import Path

import torch
from torch.nn import functional as F

from .relation import BatchCentroids, native_triplet
from .semantic import CaptionDirections
from .visual import ImageNetwork
from .crosssham import cross_camera_loss


PRETRAINED_SHA256 = 'b11a554e863a98369342ff145b79bc0e97469856922b4229c365c11911d7f649'


def loss_factors(epoch, step, batches):
    """Select auxiliaries on the absolute attempted-batch clock, including AMP skips."""
    if not 1 <= epoch <= 100 or not 0 <= step < batches:
        raise ValueError('Invalid D08 epoch or batch position')
    if epoch >= 60:
        return 1., 1.
    return (2., 0.) if ((epoch - 1) * batches + step) % 2 == 0 else (0., 2.)


class Objective:
    def __init__(self, model, batches, *, crosssham=False, seed=2026):
        self.model = model
        self.batches = batches
        self.last_losses = {}
        self.crosssham = crosssham
        self.seed = seed
        self.last_eligible_rows = 0

    def __call__(self, batch, epoch, step, steps=None):
        images, labels, cameras, keys = batch
        if not self.model.training or not torch.equal(self.model.sap.all_owners[keys], labels):
            raise ValueError('Expected one batch of images with aligned TRAIN labels and caption indices')
        sap_factor, tar_factor = loss_factors(epoch, step, self.batches)
        scores, heads = self.model(images)
        terms = [F.cross_entropy(score, labels) for score in scores]
        terms.extend(native_triplet(head, labels) for head in heads[:3])
        native = sum(terms) / len(terms)
        with torch.autocast(images.device.type, enabled=False):
            features = [head.float() for head in heads]
            zero = features[0].new_zeros(())
            # An inactive head must have no gradient, including its optimizer momentum.
            sap = self.model.sap(features[0], labels, keys, epoch) * sap_factor if sap_factor else zero
            tar = self.model.tar(features, labels, cameras, keys, epoch) * tar_factor if tar_factor else zero
            total = native + sap + tar
        self.last_losses = dict(native=native, sap=sap, tar=tar, total=total)
        if self.crosssham:
            extra, self.last_eligible_rows = cross_camera_loss(
                heads, self.model.class_list, labels, cameras, keys, epoch, step, self.seed)
            if self.last_eligible_rows:
                total = total + extra
            self.last_losses.update(crosssham=extra, total=total)
        return total

    def infer(self, images):
        return descriptors(self.model, images)

    def recalibrate(self, images):
        return self.model(images)


def build_training(num_classes, pretrained_path, teacher, batches_per_epoch, device, seed=2026, *, crosssham=False):
    """Construct the native network first, then attach the independent auxiliary heads."""
    if seed != 2026 or num_classes < 2 or batches_per_epoch < 1:
        raise ValueError('D08 reproduction requires seed 2026, TRAIN identities and a nonempty epoch')
    path = Path(pretrained_path)
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    if digest.hexdigest() != PRETRAINED_SHA256:
        raise ValueError(f'Expected original RegNet-Y-1.6GF ImageNet V1 weights at {path}')
    state = torch.load(path, map_location='cpu', weights_only=True)
    model = ImageNetwork(num_classes, state).to(device)
    params = [p for n, p in model.named_parameters() if not n.startswith('sam.') and p.requires_grad]
    lr = .05 * .01 + (.05 - .05 * .01) / 5
    optimizer = torch.optim.SGD(params, lr=lr, momentum=.9, weight_decay=5e-4, nesterov=True)
    optimizer.param_groups[0].update(name='native', lr_multiplier=1.)
    optimizer.add_param_group(dict(name='sam_gate', params=[model.sam.strength], lr_multiplier=1., weight_decay=0.))
    optimizer.add_param_group(dict(name='sam_head', params=model.sam.mixing.parameters(), lr_multiplier=1.,
                                   weight_decay=0.))
    model.sap = CaptionDirections(num_classes, teacher, seed).to(device)
    model.tar = BatchCentroids().to(device)
    optimizer.add_param_group(dict(params=model.sap.parameters()))
    return model, optimizer, Objective(model, batches_per_epoch, crosssham=crosssham, seed=seed)


def inference_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            if not k.startswith(('sap.', 'tar.'))}


def build_inference(num_classes, state_dict, device):
    """Strictly load a D08 model_final.pth tensor dictionary (including historical exports)."""
    model = ImageNetwork(num_classes)
    model.load_state_dict(state_dict, strict=True)
    return model.to(device).eval()


def descriptors(model, images):
    if model.training:
        raise ValueError('Image descriptors require eval mode')
    return model(images)
