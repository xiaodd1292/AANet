"""Portable, TRAIN-only teacher tensors bound to the rebuilt images and row order."""
import hashlib
import json
from pathlib import Path

import torch

from .splits import EXPECTED_COUNTS, REBUILT_SHA256

SCHEMA = 'aanet-d08-train-text-v1'
VALID_TRAIN_TEXT = {
    'CMshipReID': 1899, 'ship_datasets': 2852, 'ShipReID-2400': 8636,
    'VesslReID': 18794, 'warship': 4482,
}
TEACHER_KEYS = ('content', 'content_valid', 'train_labels')
# Content hashes survive reserialization and moving the project between systems.
STRICT_TEACHERS = {
    'warship': '4c92324dab24e1e8b9d693fa836676d2a40b5e0e2d6dbb88fa476efa1c13fc08',
    'VesslReID': 'b7ccc4514e18ad7168481f01b583a50b45ba9f78c01b23354be4f867afc91de3',
}


def row_identity(rows):
    """Independent of mount point; includes original row order and label ownership."""
    ordered = [(Path(p).name, pid, cam) for p, pid, cam in rows[0]]
    return hashlib.sha256(json.dumps(ordered, separators=(',', ':')).encode()).hexdigest()


def teacher_digest(teacher):
    """Identical to the historical digest_state(teacher) for a str->tensor dict."""
    h = hashlib.sha256()

    def token(data):
        h.update(str(len(data)).encode() + b':' + data)

    token(b'dict')
    token(str(len(teacher)).encode())
    for name in sorted(teacher):
        tensor = teacher[name]
        token(b'str')
        token(repr(name).encode())
        token(b'tensor')
        token(str(tensor.dtype).encode())
        token(str(tuple(tensor.shape)).encode())
        token(tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def validate(payload, dataset, rows):
    n = EXPECTED_COUNTS[dataset]['train']
    if (payload.get('schema') != SCHEMA or payload.get('dataset') != dataset
            or payload.get('rebuilt_sha256') != REBUILT_SHA256[dataset]
            or len(rows[0]) != n or payload.get('train_row_sha256') != row_identity(rows)):
        raise ValueError(f'{dataset}: teacher is for a different rebuilt split or TRAIN row order')
    teacher, report = payload['teacher'], payload['provenance']
    if set(teacher) != set(TEACHER_KEYS):
        raise ValueError('Teacher must contain TRAIN content, mask and TRAIN labels')
    content, valid, labels = (teacher[k] for k in TEACHER_KEYS)
    if (not isinstance(content, torch.Tensor) or content.shape != (n, 384)
            or content.dtype != torch.float32 or valid.dtype != torch.bool or valid.shape != (n,)
            or labels.shape != (n,) or labels.dtype != torch.long
            or not torch.equal(labels, torch.tensor([x[1] for x in rows[0]]))):
        raise ValueError('Teacher dimensions, dtype or TRAIN ownership mismatch')
    count = int(valid.sum())
    if (count != VALID_TRAIN_TEXT[dataset] or torch.count_nonzero(content[~valid])
            or not torch.isfinite(content).all()):
        raise ValueError(f'{dataset}: unexpected TRAIN text coverage or invalid vectors')
    norms = content[valid].norm(dim=-1)
    if not torch.allclose(norms, torch.ones_like(norms), atol=.002, rtol=.002):
        raise ValueError('Unnormalized TRAIN teacher vectors')
    digest = teacher_digest(teacher)
    if (report.get('train_teacher_sha256') != digest
            or (dataset in STRICT_TEACHERS and STRICT_TEACHERS[dataset] != digest)
            or report.get('valid_train_rows') != count or report.get('train_rows') != n
            or report.get('encoder') != 'sentence-transformers/all-MiniLM-L6-v2'
            or report.get('protocol') != ('strict_P03' if count == n else 'masked_P03')):
        raise ValueError('TRAIN teacher evidence mismatch')
    return teacher, report


def load_teacher(materials_dir, dataset, rows):
    path = Path(materials_dir) / (dataset + '.pt')
    if not path.is_file():
        raise FileNotFoundError(f'Missing {path}. From the project directory run python -m data.prepare --dataset {dataset} using the original materials.')
    payload = torch.load(path, weights_only=True, map_location='cpu')
    return validate(payload, dataset, rows)
