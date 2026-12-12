"""Import historical training-text assets into a self-contained D08 tensor file."""
import argparse
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import torch

from .captions import SAPCache
from .materials import SCHEMA, VALID_TRAIN_TEXT, load_teacher, row_identity, teacher_digest, validate
from .partial import read_partial
from .splits import DATASETS, REBUILT_SHA256, get_splits

PROJECT = Path(__file__).resolve().parents[1]


def prepare(dataset, data_root, materials_dir, retry_root, cache_root):
    data_root = Path(data_root).expanduser().resolve()
    materials_dir = Path(materials_dir).expanduser().resolve()
    path = materials_dir / (dataset + '.pt')
    rows = get_splits(data_root, dataset)
    if path.is_file():
        return path, load_teacher(materials_dir, dataset, rows)[1]
    if VALID_TRAIN_TEXT[dataset] == len(rows[0]):
        text = data_root / (dataset + '_sap_v2_r1')
        cache = SAPCache(text / 'mdpr_all_cache.pt', data_root / dataset, text, rows)
        content, valid = cache.lookup(rows[0], 'bounding_box_train')
        report = {k: cache.report[k] for k in ('encoder', 'cache_sha256', 'annotation_sha256',
                                                'caption_sha256', 'provenance_limitations')}
        report['protocol'] = 'strict_P03'
    else:
        content, valid, report = read_partial(data_root, dataset, rows, retry_root, cache_root)
    teacher = dict(content=content.detach().contiguous(), content_valid=valid.detach().clone(),
                   train_labels=torch.tensor([row[1] for row in rows[0]], dtype=torch.long))
    report.update(train_rows=len(rows[0]), valid_train_rows=int(valid.sum()),
                  train_teacher_sha256=teacher_digest(teacher))
    payload = dict(schema=SCHEMA, dataset=dataset, rebuilt_sha256=REBUILT_SHA256[dataset],
                   train_row_sha256=row_identity(rows), teacher=teacher, provenance=report)
    validate(payload, dataset, rows)
    materials_dir.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=materials_dir, prefix=dataset + '-', suffix='.pending', delete=False) as f:
        pending = Path(f.name)
    try:
        torch.save(payload, pending)
        validate(torch.load(pending, weights_only=True, map_location='cpu'), dataset, rows)
        with pending.open('rb+') as stream:
            os.fsync(stream.fileno())
        try:
            # On Windows rename is atomic and refuses to replace an existing target.
            if os.name == 'nt':
                os.rename(pending, path)
            else:
                os.link(pending, path)
        except FileExistsError:
            prior = load_teacher(materials_dir, dataset, rows)[1]
            if prior != report:
                raise ValueError(f'Conflicting existing teacher provenance in {path}')
    finally:
        pending.unlink(missing_ok=True)
    return path, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=(*DATASETS, 'all'), required=True)
    parser.add_argument('--data-root', type=Path, default=Path('/home/ydx/data1'))
    parser.add_argument('--materials-dir', type=Path, default=PROJECT / 'materials')
    parser.add_argument('--retry-root', type=Path, default=Path('/home/ydx/compare/diagnostics/candidate5_sap_retry'))
    parser.add_argument('--legacy-material-root', type=Path, default=Path('/home/ydx/compare/diagnostics/candidate5_masked_material'))
    args = parser.parse_args()
    errors = []
    for name in DATASETS if args.dataset == 'all' else (args.dataset,):
        try:
            path, report = prepare(name, args.data_root, args.materials_dir, args.retry_root, args.legacy_material_root)
            print(f'{name}: {report["valid_train_rows"]}/{report["train_rows"]} verified TRAIN captions -> {path}', flush=True)
        except (OSError, KeyError, ValueError, RuntimeError) as exc:
            errors.append(name)
            print(f'{name}: {type(exc).__name__}: {exc}', file=sys.stderr, flush=True)
    return int(bool(errors))


if __name__ == '__main__':
    sys.exit(main())
