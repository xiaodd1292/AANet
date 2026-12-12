"""Atomic outputs and epoch-boundary RNG recovery for a single D08 run."""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import random
import tempfile

import numpy as np
import torch


def file_hash(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            value.update(chunk)
    return value.hexdigest()


@contextmanager
def output_lock(folder):
    """OS advisory lock released even if a training process dies."""
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / '.run.lock').open('a+b') as f:
        if os.name == 'nt':
            import msvcrt
            if not f.tell():
                f.write(b'0')
                f.flush()
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def atomic_write(path, data, *, binary=False):
    path = Path(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix='.' + path.name + '-',
                                     mode='wb', delete=False) as tmp:
        temp = Path(tmp.name)
    try:
        with temp.open('wb') as stream:
            if binary:
                torch.save(data, stream)
            else:
                stream.write((json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)
                              + '\n').encode('utf-8'))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def bind_manifest(out, record):
    raw = json.dumps(record, ensure_ascii=False, sort_keys=True, allow_nan=False).encode('utf-8')
    record = dict(record, signature=hashlib.sha256(raw).hexdigest())
    path = out / 'config.json'
    if path.exists():
        if read_json(path) != record:
            raise ValueError(f'Run identity differs from {path}. Use a new output directory.')
    elif any(p.name != '.run.lock' for p in out.iterdir()):
        raise ValueError(f'The output directory already contains files without a D08 config: {out}')
    else:
        atomic_write(path, record)
    return record


def capture_rng(device):
    algorithm, state, pos, gaussian, cached = np.random.get_state()
    return dict(python=random.getstate(),
                numpy=(algorithm, torch.from_numpy(state.astype(np.int64)), pos, gaussian, cached),
                cpu=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if device.type == 'cuda' else [])


def restore_rng(state, device):
    random.setstate(state['python'])
    algorithm, values, pos, gaussian, cached = state['numpy']
    np.random.set_state((algorithm, values.numpy().astype(np.uint32), pos, gaussian, cached))
    torch.set_rng_state(state['cpu'])
    if device.type == 'cuda':
        if len(state['cuda']) != torch.cuda.device_count():
            raise ValueError('CUDA device count differs from the recovery checkpoint')
        torch.cuda.set_rng_state_all(state['cuda'])
