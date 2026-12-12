"""Read the original verified masked TRAIN cache with the candidate5 cache identity."""
import hashlib
import json
from pathlib import Path
import zipfile

import torch

from .splits import sha, REBUILT_SHA256
from .captions import semantic_fields


FIELD_NAMES = ('ship_type', 'hull_color', 'superstructure', 'distinctive_components')
ENCODER_ID = 'sentence-transformers/all-MiniLM-L6-v2'
SCHEMA = 'candidate5-train-masked-l5-v1'


def digest_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def field_sentences(attributes):
    """Use the exact historical labels/validity rules, one field at a time."""
    strings = []
    for field in FIELD_NAMES:
        masked = dict(attributes)
        masked['valid_fields'] = {k: bool(v) and k == field
                                  for k, v in attributes.get('valid_fields', {}).items()}
        strings.append(semantic_fields(masked)[1])
    return strings


def tensor_digest(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def _vectors(tensor, shape, mask, label):
    if not torch.is_tensor(tensor) or tensor.shape != shape or tensor.dtype != torch.float32:
        raise ValueError('Invalid '+label+' shape/dtype')
    if not torch.isfinite(tensor).all():
        raise ValueError('Nonfinite '+label)
    norms = tensor.norm(dim=-1)
    if mask.any() and not torch.allclose(norms[mask], torch.ones_like(norms[mask]), atol=.002, rtol=.002):
        raise ValueError('Unnormalized '+label)
    if (~mask).any() and torch.count_nonzero(tensor[~mask]):
        raise ValueError('Missing fields must have zero vectors')


def _encoder_provenance(report):
    if not isinstance(report, dict) or report.get('identifier') != ENCODER_ID:
        raise ValueError('Field encoder identity missing')
    if report.get('dimension') != 384 or report.get('max_sequence_length') != 256:
        raise ValueError('Field encoder configuration changed')
    files = report.get('files_sha256')
    if not isinstance(files, dict) or not files:
        raise ValueError('Field encoder file hashes missing')
    if not any(str(k).endswith(('.safetensors', '.bin')) for k in files):
        raise ValueError('Field encoder weight hashes missing')
    if not any('tokenizer' in k or k.endswith('vocab.txt') for k in files):
        raise ValueError('Field encoder tokenizer hashes missing')
    if not all(isinstance(k, str) and isinstance(v, str) and len(v) == 64
               and all(c in '0123456789abcdef' for c in v) for k, v in files.items()):
        raise ValueError('Invalid field encoder SHA256 evidence')


def load_field_payload(path):
    path = Path(path)
    if path.stat().st_size > 512*1024**2:
        raise ValueError('Field cache exceeds 512 MiB')
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            if sum(item.file_size for item in archive.infolist()) > 512*1024**2:
                raise ValueError('Field cache expands beyond 512 MiB')
    return torch.load(path, map_location='cpu', weights_only=True)


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def annotation(base, key):
    return base/'annotations'/(key + '.json')


def _retry_evidence(data_root, dataset, folder, image_sha):
    live = data_root / (dataset + '_sap_v2_r1')
    staged = folder / 'text'
    plan_path = folder / 'plan.json'
    plan, result = read(plan_path), read(folder / 'result.json')
    config_path = live / 'generation_config.json'
    fingerprint = read(config_path)['generation_fingerprint']
    if (not isinstance(fingerprint, str) or not fingerprint or
            result.get('status') not in ('verified', 'partial') or
            any(x.get('dataset') != dataset or x.get('image_sha256') != image_sha or
                x.get('generation_fingerprint') != fingerprint for x in (plan, result)) or
            Path(plan['data_root']).resolve() != data_root or Path(plan['text_root']).resolve() != live or
            Path(result['staged_text_root']).resolve() != staged or
            result.get('plan_sha256') != sha(plan_path) or plan.get('source_config_sha256') != sha(config_path) or
            read(staged / 'generation_config.json').get('generation_fingerprint') != fingerprint):
        raise ValueError(f'{dataset}: retry evidence differs from this dataset or generation configuration')
    accepted = set(result['accepted'])
    unresolved = set(result['unresolved'])
    targets = plan['targets']
    issues = {key: issue for issue, keys in result['issues'].items() for key in keys}
    if (accepted & unresolved or accepted | unresolved != set(targets) or set(issues) != unresolved or
            sum(len(keys) for keys in result['issues'].values()) != len(unresolved) or
            len(accepted) != len(result['accepted']) or len(unresolved) != len(result['unresolved']) or
            (result['status'] == 'partial') != bool(unresolved)):
        raise ValueError(f'{dataset}: inconsistent retry targets and outcomes')
    return live, staged, targets, accepted, issues, fingerprint, result['plan_sha256']


def _sentences(raw, key, image_sha, fingerprint):
    item = json.loads(raw.decode('utf-8-sig'))
    if (item.get('relative_path') != key or item.get('image_sha256') != image_sha or
            item.get('generation', {}).get('fingerprint') != fingerprint):
        raise ValueError('TRAIN annotation path, image or generation binding mismatch: ' + key)
    attr = item['attributes']
    valid = attr.get('valid_fields')
    uncertain = attr.get('uncertain_fields')
    components = attr.get('distinctive_components')
    if (not isinstance(valid, dict) or not all(type(valid.get(k)) is bool for k in FIELD_NAMES) or
            not isinstance(uncertain, list) or not all(isinstance(v, str) for v in uncertain) or
            not isinstance(components, list) or not all(isinstance(v, str) for v in components) or
            not all(isinstance(attr.get(k), str) for k in FIELD_NAMES[:-1])):
        raise ValueError('Malformed TRAIN annotation attributes: ' + key)
    return semantic_fields(attr)[1], field_sentences(attr)


def _train_records(image_root, rows, evidence):
    live, staged, targets, accepted, issues, fingerprint, _ = evidence
    records = []
    for filename, _, _ in rows[0]:
        image = Path(filename)
        key = image.relative_to(image_root).as_posix()
        if key.split('/', 1)[0] != 'bounding_box_train':
            raise ValueError('Expected TRAIN image: ' + key)
        original, retried = annotation(live, key), annotation(staged, key)
        issue = issues.get(key)
        image_sha = sha(image)
        if key in targets:
            previous_sha = sha(original) if original.is_file() else None
            if previous_sha != targets[key]['original_annotation_sha256']:
                raise ValueError('Original TRAIN annotation changed since retry plan: ' + key)
            if issue not in (None, 'missing_json', 'empty_content'):
                raise ValueError('Unresolved TRAIN annotation integrity issue: ' + key + ' ' + str(issue))
            source = retried
        else:
            source = original
        if issue == 'missing_json':
            if source.exists():
                raise ValueError('Retry report listed missing TRAIN JSON but file now exists: ' + key)
            content, fields, raw_sha = '', [''] * len(FIELD_NAMES), None
        else:
            raw = source.read_bytes()
            raw_sha = hashlib.sha256(raw).hexdigest()
            if key not in targets and sha(retried) != raw_sha:
                raise ValueError('Previously valid TRAIN annotation changed between original and staged copy: ' + key)
            content, fields = _sentences(raw, key, image_sha, fingerprint)
            if bool(content) != (issue != 'empty_content'):
                raise ValueError('TRAIN caption availability differs from retry outcome: ' + key)
        records.append(dict(path=key, image_sha256=image_sha, annotation_sha256=raw_sha,
                            content=content, fields=fields, issue=issue, staged_accept=key in accepted))
    if len({row['path'] for row in records}) != len(records) or not any(row['content'] for row in records):
        raise ValueError('Duplicate TRAIN rows or no verified TRAIN captions')
    return records


def _validate_cache(path, identity, unique_count, expected_files):
    payload = load_field_payload(path)
    if payload.get('identity') != identity:
        raise ValueError('Masked TRAIN cache provenance mismatch: ' + str(path))
    encoder = payload['encoder']
    _encoder_provenance(encoder)
    if encoder['files_sha256'] != expected_files:
        raise ValueError('Masked TRAIN cache encoder differs from the reference field encoder')
    vectors = payload['vectors']
    _vectors(vectors, (unique_count, 384), torch.ones(unique_count, dtype=torch.bool), 'unique TRAIN texts')
    if tensor_digest(vectors) != payload.get('vectors_sha256'):
        raise ValueError('Masked TRAIN cache vector checksum mismatch: ' + str(path))
    return vectors

# Source hashes of the original cache producer; retained to reconstruct its cache key.
SOURCE_DIGESTS = {'candidate5_masked_material.py': '01fe08c19cc01c926616fd91e30ea25a6737fc2d355db281da00e5aede9e9ffa', 'sap_data.py': 'f882a931d1b38dc4fe48a7a40339cdfe1cf54961db3e0c526b186e93a4b1dc0a', 'sap_field_data.py': 'b8612d5a0c0f3eac3772cb1d3323bba6a7ec1cb01185a865262e20b153c5397e', 'prepare_sap_field_cache.py': '6a17b46065e36a12593bf13b5fa8cc836a1d9845c1fb66b5bcc0d2ca5f2ff660'}

def read_partial(data_root, dataset, rows, retry_root, cache_root):
    rebuilt = REBUILT_SHA256[dataset]
    stage = Path(retry_root).resolve() / dataset
    retry = _retry_evidence(data_root, dataset, stage, rebuilt)
    records = _train_records(data_root / dataset, rows, retry)
    sentences = sorted({text for r in records for text in (r['content'], *r['fields']) if text})
    reference = data_root / 'warship_sap_v2_r1/sap_fields_train_v1.pt'
    encoder = load_field_payload(reference)['report']['encoder']
    _encoder_provenance(encoder)
    files = encoder['files_sha256']
    identity = dict(schema=SCHEMA, dataset=dataset, rebuilt_sha256=rebuilt,
                    train_records_sha256=digest_json(records), texts_sha256=digest_json(sentences),
                    encoder_files_sha256=digest_json(files), source_sha256=SOURCE_DIGESTS,
                    retry_plan_sha256=retry[-1])
    path = Path(cache_root) / dataset / (digest_json(identity) + '.pt')
    if not path.is_file():
        raise FileNotFoundError(f'{dataset}: expected verified masked TRAIN cache at {path}')
    encoded = _validate_cache(path, identity, len(sentences), files)
    lookup = {s: i for i, s in enumerate(sentences)}
    indices = torch.tensor([lookup.get(r['content'], -1) for r in records], dtype=torch.long)
    valid = indices.ge(0)
    content = torch.zeros((len(records), encoded.shape[1]), dtype=encoded.dtype)
    content[valid] = encoded[indices[valid]]
    return content, valid, dict(protocol='masked_P03', encoder=ENCODER_ID, cache_sha256=sha(path),
        retry_plan_sha256=retry[-1], encoder_files_sha256=identity['encoder_files_sha256'],
        caption_sha256=digest_json([(r['path'], r['content']) for r in records]),
        annotation_sha256=digest_json([(r['path'], r['annotation_sha256']) for r in records]))
