"""Rebuilt split identity, TRAIN-only PID remapping and cross-camera checks."""
from collections import defaultdict
import hashlib
from pathlib import Path
import re

REBUILT_SHA256 = {
    'CMshipReID': '9d3e1577e68f2c6583f499d5434e03f3053576b217e5f8420c75b1077ce432c1',
    'ship_datasets': 'd8cffcaf56ccf3b8b4a72fd193db34ef14c8582b35d639334f35b9dfb63ad52f',
    'ShipReID-2400': '572721ca42d0a35bede6018e9b2f61ecf4a36f0f2ef6c981afed047cd60ed24c',
    'VesslReID': '0a7e62de9664066f04f28eec7371305a24fc5d568e964be1f289f0993542a3db',
    'warship': '65a74fbc0329ab5bde83128ba717ef086d9a00aa2199442fdae23892f383cd92',
}

DATASETS = ('CMshipReID', 'ship_datasets', 'ShipReID-2400', 'VesslReID', 'warship')
# Last column is the measured number of multi-camera TRAIN identities in
# preflight_20261020_205958.json. All columns are checked again on the server.
_FIELDS = ('classes', 'test_classes', 'train', 'query', 'gallery', 'train_multi_camera_classes')
EXPECTED_COUNTS = {name: dict(zip(_FIELDS, values)) for name, values in zip(DATASETS, (
    (92, 46, 2054, 92, 925, 92),
    (67, 33, 2853, 99, 1321, 67),
    (829, 414, 8781, 875, 3480, 829),
    (831, 416, 18794, 1292, 9449, 727),
    (272, 58, 4482, 140, 934, 0),
))}

PATTERN = re.compile(r"^(\d+)_c(\d+)s\d+_.+\.(jpg|jpeg|png|bmp|webp|tif|tiff)$", re.I)


def read_splits(root, name):
    if name not in DATASETS:
        raise ValueError("Unknown rebuilt dataset: " + str(name))
    splits = []
    for split in ("bounding_box_train", "query", "bounding_box_test"):
        folder = Path(root).expanduser().resolve() / name / split
        if not folder.is_dir():
            raise FileNotFoundError(str(folder))
        rows = []
        for p in sorted(folder.iterdir()):
            match = PATTERN.fullmatch(p.name)
            if not p.is_file() or not match or int(match[2]) < 1:
                raise ValueError("Unexpected dataset entry: " + str(p))
            rows.append((str(p), int(match[1]), int(match[2]) - 1))
        if not rows:
            raise ValueError("Empty split: " + str(folder))
        splits.append(rows)
    train, query, gallery = splits
    train_ids = {p for _, p, _ in train}
    if train_ids & {p for _, p, _ in query + gallery}:
        raise ValueError("Train/test identity overlap")
    cameras = defaultdict(set)
    for _, pid, camera in gallery:
        cameras[pid].add(camera)
    if any(not cameras[pid] - {camera} for _, pid, camera in query):
        raise ValueError("Query without cross-camera positive")
    mapping = {p: i for i, p in enumerate(sorted(train_ids))}
    return [(p, mapping[pid], c) for p, pid, c in train], query, gallery, mapping


def split_counts(rows):
    train, query, gallery, mapping = rows
    cameras = defaultdict(set)
    for _, pid, camera in train:
        cameras[pid].add(camera)
    return dict(classes=len(mapping), train=len(train), query=len(query), gallery=len(gallery),
                test_classes=len({pid for _, pid, _ in query+gallery}),
                train_multi_camera_classes=sum(len(values)>1 for values in cameras.values()))


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''): h.update(block)
    return h.hexdigest()


def file_manifest(image_root, rows):
    digest = hashlib.sha256()
    for split in rows[:3]:
        for filename, _, _ in split:
            path = Path(filename)
            key = path.relative_to(image_root).as_posix()
            digest.update(f'{key}\t{sha(path)}\n'.encode())
    return digest.hexdigest()


def get_splits(data_root, dataset):
    rows = read_splits(data_root, dataset)
    if split_counts(rows) != EXPECTED_COUNTS[dataset]:
        raise ValueError(f'{dataset}: split sizes or identity counts differ from the rebuilt dataset')
    observed = file_manifest(Path(data_root).resolve() / dataset, rows)
    if observed != REBUILT_SHA256[dataset]:
        raise ValueError(f'{dataset}: rebuilt image fingerprint mismatch: {observed}')
    return rows
