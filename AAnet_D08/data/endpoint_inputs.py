"""Record the last TRAIN epoch exactly once, then replay its actual tensors for BN."""
from hashlib import sha256
from math import prod
import os
from pathlib import Path
import shutil

import torch


POLICY = 'record actual epoch-100 TRAIN tensors; SHA256-verified replay for BN'
SCRATCH = '.two5-epoch100.raw'


def release_completed_run(folder):
    """Drop resumable state only after the completed full endpoint has been verified."""
    folder = Path(folder)
    scratch = folder / SCRATCH
    for path in (folder / 'train_recovery.pth', scratch, scratch.with_suffix('.partial')):
        path.unlink(missing_ok=True)


class EndpointInputs:
    """Wrap the original loader without changing its training draws or checkpoint format."""

    def __init__(self, native, out, size):
        self.native = native
        self.path = Path(out) / SCRATCH
        self.partial = self.path.with_suffix('.partial')
        if self.path.is_symlink() or self.partial.is_symlink():
            raise ValueError('Unexpected symlink in TRAIN input scratch')
        n = self.native.batch_size
        self.spec = [((n, 3, *size), torch.float32)] + [((n,), torch.int64)] * 3
        self.headers = [(str(dtype) + ':' + str(shape) + ':').encode() for shape, dtype in self.spec]
        self.bytes_per_batch = sum(prod(shape) * dtype.itemsize
                                   for shape, dtype in self.spec)
        self.target = None

    def __len__(self):
        return len(self.native)

    @property
    def last_fingerprint(self):
        return self.native.last_fingerprint

    def set_epoch(self, epoch):
        self.native.set_epoch(epoch)

    def state_dict(self):
        return self.native.state_dict()

    def load_state_dict(self, state):
        self.native.load_state_dict(state)
        if self.native.epoch == 100:
            self.target = self.last_fingerprint
            if not self.target or self.target.get('epoch') != 100:
                raise ValueError('Missing epoch-100 TRAIN fingerprint in checkpoint')

    def __iter__(self):
        if self.native.epoch != 100:
            yield from self.native
        elif self.target is None:
            yield from self._capture()
        else:
            yield from self._replay()

    def _capture(self):
        # A stale partial file belongs to an interrupted pass through this same run.
        self.path.unlink(missing_ok=True)
        with self.partial.open('wb') as dst:
            needed = len(self) * self.bytes_per_batch
            if shutil.disk_usage(self.path.parent).free < needed:
                raise OSError(f'Epoch-100 TRAIN recording requires {needed:,} free bytes')
            for batch in self.native:
                if len(batch) != len(self.spec):
                    raise ValueError('Unexpected TRAIN batch inventory')
                for tensor, (shape, dtype) in zip(batch, self.spec):
                    if tensor.device.type != 'cpu' or tensor.dtype != dtype or tuple(tensor.shape) != shape:
                        raise ValueError('Unexpected TRAIN tensor shape, dtype or device')
                    raw = memoryview(tensor.detach().contiguous().numpy()).cast('B')
                    if dst.write(raw) != raw.nbytes:
                        raise OSError('Incomplete epoch-100 TRAIN tensor write')
                yield batch
            if dst.tell() != needed or self.last_fingerprint['batches'] != len(self):
                raise ValueError('Incomplete epoch-100 TRAIN tensor recording')
            dst.flush()
            os.fsync(dst.fileno())
        os.replace(self.partial, self.path)
        self.target = self.last_fingerprint

    def _replay(self):
        image_hash, metadata_hash = sha256(), sha256()
        with self.path.open('rb') as src:
            for _ in range(len(self)):
                batch = []
                for index, ((shape, dtype), header) in enumerate(zip(self.spec, self.headers)):
                    tensor = torch.empty(shape, dtype=dtype)
                    raw = memoryview(tensor.numpy()).cast('B')
                    if src.readinto(raw) != raw.nbytes:
                        raise ValueError('Truncated epoch-100 TRAIN recording')
                    image_hash.update(header)
                    image_hash.update(raw)
                    if index:
                        metadata_hash.update(header)
                        metadata_hash.update(raw)
                    batch.append(tensor)
                yield batch
            if src.read(1):
                raise ValueError('Trailing bytes in epoch-100 TRAIN recording')
        observed = dict(epoch=100, batches=len(self), images=len(self) * self.native.batch_size,
                        sha256=image_hash.hexdigest(), metadata_sha256=metadata_hash.hexdigest())
        if observed != self.target:
            raise ValueError('BN replay bytes differ from the actual epoch-100 TRAIN fingerprint')
        self.native.last_fingerprint = observed

