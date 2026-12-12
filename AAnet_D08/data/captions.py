"""Strict per-image SAP cache validation. IDs/cameras never select text."""
import hashlib
import json
from pathlib import Path, PurePosixPath
import zipfile
import torch

SPLITS=('bounding_box_train','query','bounding_box_test')
TYPES=['tug','warship','tanker','sailboat','passenger ship','high speed ship','fishing boat','cargo ship','other']
VIEWS=['front','front oblique','side','rear oblique','rear']
CARGO=['empty','partially loaded','fully loaded']


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''): h.update(block)
    return h.hexdigest()


def semantic_fields(a):
    # Exact historical prepare_sap_cache.py sentence construction for digest verification.
    uncertain=set(a.get('uncertain_fields',[]))
    def valid(k):
        v=a.get(k)
        return bool(a.get('valid_fields',{}).get(k,False)) and k not in uncertain and bool(v) and v not in ('unknown','not applicable')
    targets=[vocab.index(a[k]) if valid(k) and a[k] in vocab else -1
             for k,vocab in [('ship_type',TYPES),('viewpoint',VIEWS),('cargo_state',CARGO)]]
    fields=[('ship_type','Vessel type'),('hull_color','Hull color'),('superstructure','Superstructure'),('distinctive_components','Visible components')]
    def sentence(items):
        return '. '.join(label+': '+(', '.join(a[k]) if isinstance(a[k],list) else str(a[k])) for k,label in items if valid(k))
    return targets,sentence(fields),sentence(fields+[('viewpoint','View'),('cargo_state','Cargo state'),('cargo_description','Cargo')])


class SAPCache:
    def __init__(self,cache_path,image_root,text_root,rows=None):
        self.image_root=Path(image_root).resolve(); text_root=Path(text_root).resolve()
        cache_path=Path(cache_path)
        if cache_path.stat().st_size>512*1024**2: raise ValueError('SAP cache exceeds 512 MiB limit')
        if zipfile.is_zipfile(cache_path):
            with zipfile.ZipFile(cache_path) as z:
                if sum(x.file_size for x in z.infolist())>512*1024**2: raise ValueError('SAP cache expands beyond size limit')
        c=torch.load(cache_path,map_location='cpu',weights_only=True)
        if not isinstance(c,dict) or c.get('version')!=1: raise ValueError('Expected SAP cache v1 dictionary')
        paths=c.get('paths')
        if not isinstance(paths,list) or not paths or any(not isinstance(k,str) for k in paths): raise ValueError('Invalid cache paths')
        if len(set(paths))!=len(paths): raise ValueError('Duplicate cache paths')
        for k in paths:
            p=PurePosixPath(k)
            if p.is_absolute() or '..' in p.parts or '\\' in k or ':' in k or p.as_posix()!=k or p.parts[0] not in SPLITS:
                raise ValueError('Invalid image-relative cache key: '+k)
        self.paths=paths; self.index={k:i for i,k in enumerate(paths)}; n=len(paths)
        if rows is None:
            files=[p for s in SPLITS for p in (self.image_root/s).iterdir()
                   if p.is_file() and p.suffix.lower() in {'.jpg','.jpeg','.png','.bmp','.webp'}]
        else: files=[Path(row[0]) for split in rows[:3] for row in split]
        expected={p.resolve().relative_to(self.image_root).as_posix():p for p in files}
        if set(expected)!=set(paths): raise ValueError('Image/cache path sets differ; never remap by filename or identity')
        if not isinstance(c.get('image_sha256'),list) or len(c['image_sha256'])!=n: raise ValueError('Invalid cache image hashes')
        report=c.get('report',{})
        if not isinstance(report,dict) or report.get('dimension')!=384: raise ValueError('Cache dimension/provenance missing')
        if report.get('encoder')!='sentence-transformers/all-MiniLM-L6-v2': raise ValueError('This recipe requires the verified MiniLM cache encoder')
        if report.get('max_sequence_length')!=256: raise ValueError('Unexpected encoder sequence length')
        for kind in ('content','full'):
            t,mask=c.get(kind),c.get(kind+'_valid')
            if not torch.is_tensor(t) or t.shape!=(n,384) or t.dtype!=torch.float32 or not torch.isfinite(t).all():
                raise ValueError('Invalid '+kind+' vectors')
            if not torch.is_tensor(mask) or mask.shape!=(n,) or mask.dtype!=torch.bool: raise ValueError('Invalid '+kind+' mask')
            norms=t.norm(dim=1)
            if mask.any() and not torch.allclose(norms[mask],torch.ones_like(norms[mask]),atol=.002,rtol=.002):
                raise ValueError(kind+' valid vectors are not normalized')
            if (~mask).any() and torch.count_nonzero(t[~mask]): raise ValueError('Missing text must have zero vectors')
        if not bool(c['content_valid'].all()): raise ValueError('Strict caption cache requires valid content for every image')
        targets=c.get('targets')
        if not torch.is_tensor(targets) or targets.shape!=(n,3) or targets.dtype!=torch.int64: raise ValueError('Invalid attribute pseudo-targets')
        records=[]; data=hashlib.sha256(); annotations=hashlib.sha256(); fingerprints=set(); generators=set(); models=set(); revisions=set()
        # Read in producer's sorted relative-path order, NOT cache row order.
        for key in sorted(expected):
            i=self.index[key]; image_hash=sha(expected[key]); path=text_root/'annotations'/Path(key+'.json')
            a=json.loads(path.read_text(encoding='utf-8-sig'))
            if a.get('relative_path')!=key or a.get('image_sha256')!=image_hash or c['image_sha256'][i]!=image_hash:
                raise ValueError('Image/annotation/cache SHA mismatch: '+key)
            target,content,full=semantic_fields(a['attributes'])
            if targets[i].tolist()!=target: raise ValueError('Attribute mismatch: '+key)
            if bool(c['content_valid'][i])!=bool(content) or bool(c['full_valid'][i])!=bool(full): raise ValueError('Text mask mismatch: '+key)
            records.append(dict(path=key,image_sha256=image_hash,targets=target,content=content,full=full))
            data.update(json.dumps([key,image_hash]).encode())
            annotations.update(json.dumps([key,sha(path)]).encode())
            generation=a.get('generation',{})
            fingerprints.add(generation.get('fingerprint')); generators.add(generation.get('generator_sha256'))
            models.add(generation.get('model')); revisions.add(generation.get('model_revision'))
        caption_hash=hashlib.sha256(json.dumps(records,sort_keys=True).encode()).hexdigest()
        if caption_hash!=report.get('caption_sha256'): raise ValueError('Caption content digest differs from cache producer report')
        if len(fingerprints)!=1 or None in fingerprints or sorted(fingerprints)!=report.get('generation_fingerprints'):
            raise ValueError('Mixed or mismatching annotation-generation fingerprints')
        self.dimension=384; self.content=c['content'].detach().contiguous(); self.valid=c['content_valid'].clone()
        train_indices=[self.index[k] for k in sorted(expected) if k.startswith('bounding_box_train/')]
        if not train_indices: raise ValueError('No training content')
        self.train_mean=torch.nn.functional.normalize(self.content[train_indices].mean(0),dim=0,eps=1e-6)
        self.report=dict(cache_sha256=sha(cache_path),data_sha256=data.hexdigest(),annotation_sha256=annotations.hexdigest(),
            caption_sha256=caption_hash,dimension=384,encoder=report['encoder'],max_sequence_length=256,
            counts={s:sum(k.startswith(s+'/') for k in paths) for s in SPLITS},
            generation_fingerprints=sorted(fingerprints),generator_sha256=sorted(str(x) for x in generators),
            generation_models=sorted(str(x) for x in models),generation_revisions=sorted(str(x) for x in revisions),
            cache_bytes=cache_path.stat().st_size,verified_all_image_annotation_hashes=True,
            content_valid=n,train_mean_rows=len(train_indices),
            provenance_limitations=['Encoder exact revision/weights hash absent from historical cache.',
                'Caption digest and image bindings verified; embeddings not independently re-encoded.',
                'Generated semantic labels are weak predictions, not ground truth.'])
        summary=text_root/'summary.json'
        if summary.exists():
            summary_data=json.loads(summary.read_text(encoding='utf-8-sig'))
            self.report['offline_caption_seconds_reported']=summary_data.get('elapsed_seconds')
        # Test pseudo-labels/full text are not retained in the runtime cache interface.
        del c,targets,records

    def lookup(self,rows,split):
        if split not in SPLITS: raise ValueError('Explicit known split required')
        indices=[]
        for row in rows:
            path=row[0] if not isinstance(row,(str,Path)) else row
            key=Path(path).resolve().relative_to(self.image_root).as_posix()
            if not key.startswith(split+'/'): raise ValueError('Text from another split requested: '+key)
            indices.append(self.index[key])
        return self.content[indices].clone(),self.valid[indices].clone()
