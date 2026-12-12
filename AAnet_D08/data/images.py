"""Identical epoch input streams for both continuations, independent of model RNG."""
from copy import deepcopy
import hashlib
import math
import random
import numpy as np
import torch
from torch.utils.data import DataLoader, Sampler
from PIL import Image
from torch.utils.data import Dataset, default_collate
from torchvision import transforms as T


class Images(Dataset):
    def __init__(self, rows, size, mean, std, train=False, erase=0):
        self.rows = rows
        spatial = [T.Resize(size)]
        if train:
            spatial.extend([T.RandomHorizontalFlip(), T.Pad(10), T.RandomCrop(size)])
        self.spatial = T.Compose(spatial)
        self.tensor = T.Compose([T.ToTensor(), T.Normalize(mean, std)])
        # RandomErasing still consumes a CPU RNG draw when its probability is zero.
        self.erase = T.RandomErasing(p=0, value='random') if train else None
        if erase:
            raise ValueError('External erasing is disabled in D08')

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        path, pid, cam = self.rows[index]
        with Image.open(path) as image:
            clean = self.tensor(self.spatial(image.convert('RGB')))
        return self.erase(clean) if self.erase is not None else clean, pid, cam


POLICY = 'paired-epoch-input-v1'


def derived_seed(*parts):
    text = ':'.join(map(str, parts)).encode()
    return int.from_bytes(hashlib.sha256(text).digest()[:8], 'little') & 0x7fffffffffffffff


class PairedImages(Images):
    def __getitem__(self, request):
        index, seed = request
        python_state, numpy_state = random.getstate(), np.random.get_state()
        try:
            with torch.random.fork_rng(devices=[]):
                random.seed(seed); np.random.seed(seed % 2**32)
                # Use CPU generator only; never reseed CUDA inside a data worker.
                torch.random.default_generator.manual_seed(seed)
                return (*super().__getitem__(index), index)
        finally:
            random.setstate(python_state); np.random.set_state(numpy_state)


class PairedPK(Sampler):
    def __init__(self, rows, batch_size, k, seed):
        self.groups = {}
        for index,(_,pid,_) in enumerate(rows):
            self.groups.setdefault(pid, []).append(index)
        self.batch_size, self.k, self.seed = batch_size, k, seed
        self.p, self.steps, self.epoch = batch_size//k, math.ceil(len(rows)/batch_size), 0
        if batch_size % k or self.p < 2 or len(self.groups) < self.p:
            raise ValueError('Invalid P x K training batch')

    def __len__(self):
        return self.steps

    def __iter__(self):
        if self.epoch < 1:
            raise ValueError('Set absolute epoch before creating the input iterator')
        rng = random.Random(derived_seed(self.seed, self.epoch, 'PK'))
        for step in range(self.steps):
            indices = [index for pid in rng.sample(sorted(self.groups), self.p)
                       for index in rng.choices(self.groups[pid], k=self.k)]
            yield [(index, derived_seed(self.seed,self.epoch,step,position,index,'augmentation'))
                   for position,index in enumerate(indices)]


class PairedEpochLoader:
    def __init__(self, rows, size, mean, std, seed, workers=4, batch_size=24, k=4, pin_memory=True):
        self.seed, self.workers, self.epoch = seed, workers, 0
        self.batch_size, self.k, self.last_fingerprint = batch_size, k, None
        self.sampler = PairedPK(rows, batch_size, k, seed)
        self.generator = torch.Generator()
        self.loader = DataLoader(PairedImages(rows,size,mean,std,train=True,erase=0),
            batch_sampler=self.sampler, num_workers=workers, pin_memory=pin_memory,
            generator=self.generator, persistent_workers=False)
        self._active = False
        self.last_batch_trace = None

    def __len__(self):
        return len(self.sampler)

    def set_epoch(self, epoch):
        if type(epoch) is not int or not 1 <= epoch <= 100 or self._active:
            raise ValueError('Invalid epoch or an input iterator is still active')
        self.epoch = self.sampler.epoch = epoch
        self.generator.manual_seed(derived_seed(self.seed,epoch,'workers'))

    def __iter__(self):
        if self._active or self.epoch < 1:
            raise ValueError('Set epoch and finish previous iterator before training')
        self._active = True
        self.last_batch_trace = None
        actual, metadata = hashlib.sha256(), hashlib.sha256()
        count = images = 0
        prefixes = []
        try:
            self.generator.manual_seed(derived_seed(self.seed, self.epoch, 'workers'))
            for batch in self.loader:
                for index, tensor in enumerate(batch):
                    value = tensor.detach().cpu().contiguous()
                    header = (str(value.dtype)+':'+str(tuple(value.shape))+':').encode()
                    data = value.numpy().tobytes()
                    actual.update(header)
                    actual.update(data)
                    if index:
                        metadata.update(header)
                        metadata.update(data)
                count += 1
                images += len(batch[1])
                prefixes.append(dict(batch=count, images=images, sha256=actual.hexdigest(),
                                     metadata_sha256=metadata.hexdigest()))
                yield batch
            self.last_fingerprint = dict(epoch=self.epoch, batches=count, images=images,
                                         sha256=actual.hexdigest(), metadata_sha256=metadata.hexdigest())
            self.last_batch_trace = dict(epoch=self.epoch, batches=count, images=images, prefixes=prefixes)
        finally:
            self._active = False

    def state_dict(self):
        if self._active:
            raise ValueError('Checkpoint only at an exhausted epoch boundary')
        return dict(policy=POLICY, seed=self.seed, epoch=self.epoch, workers=self.workers,
            batch_size=self.batch_size, k=self.k, steps=len(self), last_fingerprint=deepcopy(self.last_fingerprint))

    def load_state_dict(self, state):
        expected = self.state_dict()
        for key in ('policy','seed','workers','batch_size','k','steps'):
            if state.get(key) != expected[key]:
                raise ValueError('Input schedule changed: '+key)
        epoch = state.get('epoch')
        if type(epoch) is not int or not 0 <= epoch <= 100:
            raise ValueError('Invalid saved input epoch')
        if epoch:
            self.set_epoch(epoch)
        else:
            self.epoch = self.sampler.epoch = 0
        self.last_fingerprint = deepcopy(state.get('last_fingerprint'))


def smoke_batches(train_rows, size, mean, std, seed=2026):
    """Actual TRAIN keys, two disjoint image sets with within-identity positives."""
    groups = {}
    for index, (_, pid, _) in enumerate(train_rows):
        groups.setdefault(pid, []).append(index)
    identities = [pid for pid in sorted(groups) if len(groups[pid]) >= 6][:6]
    if len(identities) != 6:
        raise ValueError('Smoke needs six TRAIN identities with six distinct images each')
    data = PairedImages(train_rows, size, mean, std, train=True, erase=0)
    sets = [[index for pid in identities for index in groups[pid][start:start+3]] for start in (0, 3)]
    return tuple(default_collate([data[(index, derived_seed(seed, index, 'combo-smoke'))]
                                 for index in indices]) for indices in sets)
