"""The frozen D08 training and retrieval protocol."""
import math
from pathlib import Path
import random
import sys
import time
import zipfile

import numpy as np
import PIL
import torch
import torchvision
from torch.utils.data import DataLoader

from data import EXPECTED_COUNTS, Images, PairedEpochLoader, REBUILT_SHA256, get_splits, load_teacher, smoke_batches
from data.endpoint_inputs import EndpointInputs, POLICY as BN_INPUT_POLICY, release_completed_run
from data.images import PairedImages, derived_seed
from metrics import evaluate
from model import build_inference, build_training, descriptors, inference_state
from model.crosssham import coefficient, recipe
from run_state import (atomic_write, bind_manifest, capture_rng, file_hash, output_lock,
                       read_json, restore_rng)


SEED = 2026
BATCH_SIZE = 24
EPOCHS = 100
SIZE = [384, 128]
MEAN = [.485, .456, .406]
STD = [.229, .224, .225]


def lr_multiplier(index):
    """LambdaLR receives a zero-based index. Original LR stays constant after epoch 60."""
    epoch = index + 1
    if epoch <= 5:
        return (.0005 + (.05 - .0005) * epoch / 5) / .0104
    return (.5 * .05 * (math.cos(math.pi * (min(epoch, 60) - 5) / 70) + 1)) / .0104


def source_hashes():
    root = Path(__file__).resolve().parent
    sources = [root / name for name in ('engine.py', 'metrics.py', 'run_state.py')]
    for package in ('model', 'data'):
        sources.extend((root / package).rglob('*.py'))
    return {p.relative_to(root).as_posix(): file_hash(p) for p in sorted(sources)}


def manifest(dataset, mode, device, weight, materials, rows, workers):
    train, query, gallery, mapping = rows
    environment = dict(python=sys.version.split()[0], torch=str(torch.__version__),
                       numpy=np.__version__, torchvision=str(torchvision.__version__),
                       pillow=PIL.__version__, cuda=torch.version.cuda, device=str(device),
                       cudnn=torch.backends.cudnn.version(),
                       cudnn_benchmark=torch.backends.cudnn.benchmark,
                       cudnn_deterministic=torch.backends.cudnn.deterministic,
                       cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,
                       matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32)
    if device.type == 'cuda':
        environment['gpu'] = torch.cuda.get_device_name(device)
    return dict(dataset=dataset, configuration='D08', seed=SEED, mode=mode, workers=workers,
                shape=SIZE, normalization=dict(mean=MEAN, std=STD),
                batch_size=BATCH_SIZE, instances_per_identity=4, epochs=EPOCHS,
                average_epochs=[60, 100], schedule='SAP x2 / TAR x2 alternating attempted batches '
                'through epoch 59, then SAP x1 + TAR x1',
                optimizer='Nesterov SGD; native and SAP weight decay .0005; SAM weight decay 0',
                pretraining_sha256=file_hash(weight), source_sha256=source_hashes(),
                data_sha256=REBUILT_SHA256[dataset], train_material=materials,
                counts=dict(classes=len(mapping), train=len(train), query=len(query), gallery=len(gallery)),
                evaluation_inputs='image', precision='AMP FP16 training / FP32 BN recalibration and retrieval'
                if device.type == 'cuda' else 'CPU FP32 test', environment=environment)


def load_export(path):
    with zipfile.ZipFile(path) as archive:
        bad = archive.testzip()
        if bad is not None:
            raise ValueError(f'Checkpoint CRC mismatch: {bad}')
    state = torch.load(path, map_location='cpu', weights_only=True)
    if (not isinstance(state, dict) or not state or any(k.startswith(('sap.', 'tar.')) for k in state)
            or not any(k.startswith('sam.') for k in state)
            or not all(torch.is_tensor(v) and torch.isfinite(v).all() for v in state.values())):
        raise ValueError('Invalid D08 image-only checkpoint')
    return state


@torch.no_grad()
def export(model, sample, classes, path):
    model.eval()
    expected = descriptors(model, sample)
    if not torch.isfinite(expected).all() or not expected.norm(dim=1).any():
        raise ValueError('Image-only export produced invalid descriptors')
    state = inference_state(model)
    atomic_write(path, state, binary=True)
    disk = load_export(path)
    if set(state) != set(disk) or any(not torch.equal(v.cpu(), disk[k]) for k, v in state.items()):
        raise ValueError('Serialized parameters or buffers changed')
    fresh = build_inference(classes, disk, sample.device)
    actual = descriptors(fresh, sample)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
    return file_hash(path), fresh


@torch.no_grad()
def retrieval(model, rows, device, workers):
    _, query, gallery, _ = rows
    loader = DataLoader(Images(query + gallery, SIZE, MEAN, STD), batch_size=16,
                        shuffle=False, num_workers=workers)
    model.eval()
    features = []
    for images, _, _ in loader:
        features.append(descriptors(model, images.to(device)).float().cpu())
    values = torch.cat(features)
    if (values.shape != (len(query) + len(gallery), 1280) or not torch.isfinite(values).all()
            or not values.norm(dim=1).any()):
        raise ValueError('Invalid final descriptors')
    q, g = torch.nn.functional.normalize(values, dim=1).split([len(query), len(gallery)])
    distances = (q.square().sum(1)[:, None] + g.square().sum(1)[None, :] - 2 * q @ g.T).clamp_min(0)
    return evaluate(distances.numpy(), *[np.array([row[i] for row in split])
                                        for i in (1, 2) for split in (query, gallery)])


def evaluate_checkpoint(checkpoint, dataset, data_root, *, workers=4, device='cuda'):
    """Re-score either a historical D08 raw image state or a freshly exported D08 state."""
    rows = get_splits(Path(data_root), dataset)
    model = build_inference(len(rows[3]), load_export(Path(checkpoint)), torch.device(device))
    return retrieval(model, rows, device, workers)


def crosssham_smoke_probe(train_rows, objective, device):
    """Exercise real cross-camera pairs, independently of the fixed native smoke batches."""
    by_id = {}
    for index, (_, label, camera) in enumerate(train_rows):
        if label >= 0 and camera >= 0:
            by_id.setdefault(label, {}).setdefault(camera, index)
    keys = []
    for label in sorted(by_id):
        cameras = by_id[label]
        if len(cameras) >= 2:
            keys.extend(cameras[c] for c in sorted(cameras)[:2])
            if len(keys) == 6:
                break
    if not keys:
        return dict(status='no_cross_camera_train_pairs', eligible_rows=0)
    data = PairedImages(train_rows, SIZE, MEAN, STD, train=True)
    batch = torch.utils.data.default_collate([data[i, derived_seed(SEED, i, 'crosscam-smoke')] for i in keys])
    model = objective.model
    rng = capture_rng(device)
    buffers = {name: value.detach().clone() for name, value in model.named_buffers()}
    training = model.training
    try:
        model.train()
        with torch.autocast(device.type, enabled=device.type == 'cuda'):
            objective([t.to(device) for t in batch], 30, 0)
            term = objective.last_losses['crosssham']
        if objective.last_eligible_rows != len(keys) or not term.requires_grad or not torch.isfinite(term):
            raise ValueError('Cross-camera smoke did not reach all eligible rows')
        grad = torch.autograd.grad(term * 1024., model.class_list[0].weight)[0]
        if not torch.isfinite(grad).all() or not grad.ne(0).any():
            raise ValueError('Cross-camera smoke produced invalid or zero auxiliary gradients')
        return dict(status='gradient_verified', eligible_rows=len(keys))
    finally:
        with torch.no_grad():
            for name, value in model.named_buffers():
                value.copy_(buffers[name])
        model.train(training)
        restore_rng(rng, device)
        objective.last_losses = {}
        objective.last_eligible_rows = 0


def smoke_test(rows, loader, model, optimizer, objective, scaler, device, out):
    batches = [[v.to(device) for v in b] for b in smoke_batches(rows[0], SIZE, MEAN, STD, SEED)]
    stepped = []
    hook = optimizer.register_step_post_hook(lambda *_: stepped.append(True))
    connected = dict(sap=False, tar=False)
    initial = {k: v.detach().clone() for k, v in model.class_list.named_parameters()}
    model.train()
    try:
        # Two 10-step probes from the original smoke schedule exercise exclusive and joint slots.
        for i in range(20):
            epoch = (30 if i < 10 else 60) + (i % 10) // len(loader)
            step = (i % 10) % len(loader)
            before = capture_rng(device)
            buffers = {name: t.detach().clone() for name, t in model.named_buffers()}
            for attempt in range(9):
                if attempt:
                    restore_rng(before, device)
                    with torch.no_grad():
                        for name, t in model.named_buffers():
                            t.copy_(buffers[name])
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device.type, enabled=scaler.is_enabled()):
                    loss = objective(batches[i % 2], epoch, step, max(step + 1, 1))
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite smoke loss')
                shared = next(p for p in model.layer3.parameters() if p.requires_grad)
                gradients = {}
                for key in connected:
                    term = objective.last_losses[key]
                    grad = (torch.autograd.grad(scaler.scale(term), shared, retain_graph=True,
                                                allow_unused=True)[0] if term.requires_grad else None)
                    gradients[key] = bool(grad is not None and torch.isfinite(grad).all() and grad.abs().any())
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                scaler.step(optimizer)
                scaler.update()
                if len(stepped) == i + 1:
                    for key in connected:
                        connected[key] |= gradients[key]
                    print(f'SMOKE D08 {i+1}/20 loss={float(loss.detach()):.6f}', flush=True)
                    break
            else:
                raise FloatingPointError('Persistent AMP overflow in smoke')
    finally:
        hook.remove()
    if not all(connected.values()) or all(torch.equal(v, initial[k]) for k, v in model.class_list.named_parameters()):
        raise ValueError('Smoke did not exercise both auxiliary gradients and update the native classifier')
    digest, _ = export(model, batches[0][0], len(rows[3]), out / 'smoke_inference.pth')
    return dict(status='smoke_passed', updates=len(stepped), auxiliary_gradient_observed=connected,
                weight_sha256=digest)


def fit(model, optimizer, objective, loader, scheduler, scaler, device, out, signature):
    """Save one rolling checkpoint at the end of each epoch, before averaging is applied."""
    checkpoint = out / 'train_recovery.pth'
    epoch, updates, elapsed, snapshots = 0, 0, 0., 0
    average = {}
    if checkpoint.is_file():
        saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
        if saved['signature'] != signature:
            raise ValueError('Training checkpoint has a different run identity')
        epoch, updates, elapsed = saved['epoch'], saved['updates'], saved['elapsed']
        snapshots, average = saved['snapshots'], saved['average']
        if not 0 <= epoch <= EPOCHS or snapshots != max(epoch - 59, 0):
            raise ValueError('Invalid epoch boundary or parameter average in recovery checkpoint')
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        scheduler.load_state_dict(saved['scheduler'])
        scaler.load_state_dict(saved['scaler'])
        loader.load_state_dict(saved['loader'])
        restore_rng(saved['rng'], device)
        del saved
        print(f'RESUME D08 after epoch {epoch}', flush=True)

    def save():
        state = dict(signature=signature, epoch=epoch, elapsed=elapsed, updates=updates,
                     snapshots=snapshots, average=average, model=model.state_dict(),
                     optimizer=optimizer.state_dict(), scaler=scaler.state_dict(),
                     scheduler=scheduler.state_dict(), loader=loader.state_dict(), rng=capture_rng(device))
        atomic_write(checkpoint, state, binary=True)

    if not checkpoint.is_file():
        save()
    diagnostics = out / 'epochs'
    diagnostics.mkdir(exist_ok=True)

    def committed(*unused):
        nonlocal updates
        updates += 1

    hook = optimizer.register_step_post_hook(committed)
    started, prior = time.monotonic(), elapsed
    try:
        for epoch in range(epoch + 1, EPOCHS + 1):
            model.train()
            loader.set_epoch(epoch)
            before, total = updates, 0.
            aux_sums = dict(sap=0., tar=0.)
            crosssham = getattr(objective, 'crosssham', False)
            scheduled_rows = eligible_rows = 0
            if crosssham:
                aux_sums['crosssham'] = 0.
            primary_lr = optimizer.param_groups[0]['lr']
            for step, batch in enumerate(loader):
                optimizer.zero_grad(set_to_none=True)
                tensors = [t.to(device, non_blocking=True) for t in batch]
                with torch.autocast(device.type, enabled=scaler.is_enabled()):
                    loss = objective(tensors, epoch, step, len(loader))
                if crosssham and coefficient(epoch):
                    scheduled_rows += len(tensors[1])
                    eligible_rows += objective.last_eligible_rows
                value = float(loss.detach())
                if not math.isfinite(value):
                    raise FloatingPointError(f'Nonfinite loss at epoch {epoch}, batch {step+1}')
                total += value
                taken = updates
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                if not scaler.is_enabled() and any(p.grad is not None and not torch.isfinite(p.grad).all()
                                                   for p in model.parameters()):
                    raise FloatingPointError(f'Nonfinite gradients at epoch {epoch}, batch {step+1}')
                scaler.step(optimizer)
                scaler.update()
                if taken != updates:
                    for name in aux_sums:
                        aux_sums[name] += float(objective.last_losses[name].detach())
                if step == 0 or (step + 1) % 50 == 0 or step + 1 == len(loader):
                    print(f'train D08 epoch {epoch}/100 batch {step+1}/{len(loader)} loss={value:.6f}',
                          flush=True)
            count = updates - before
            if count < 1:
                raise FloatingPointError(f'No successful optimizer updates at epoch {epoch}')
            scheduler.step()
            if epoch >= 60:
                snapshots += 1
                for name, param in model.named_parameters():
                    value = param.detach().float().cpu()
                    if snapshots == 1:
                        average[name] = value.clone()
                    else:
                        average[name].add_((value - average[name]) / snapshots)
            stats = dict(epoch=epoch, lr=primary_lr, loss=total / len(loader),
                         sap_loss=aux_sums['sap'] / count, tar_loss=aux_sums['tar'] / count,
                         optimizer_updates=count, amp_skipped=len(loader) - count, inputs=loader.last_fingerprint)
            if crosssham:
                stats.update(crosssham_loss=aux_sums['crosssham'] / count, scheduled_rows=scheduled_rows,
                             eligible_rows=eligible_rows)
            atomic_write(diagnostics / f'{epoch:03d}.json', stats)
            elapsed = prior + time.monotonic() - started
            save()
    finally:
        hook.remove()
    return average, snapshots, elapsed, updates


@torch.no_grad()
def recalibrate(model, objective, average, loader, expected, device):
    if set(average) != set(dict(model.named_parameters())):
        raise ValueError('Parameter-average inventory differs from model')
    for name, param in model.named_parameters():
        param.copy_(average[name])
    model.train()
    momenta = {}
    for name, module in model.named_modules():
        if not name.startswith(('sap.', 'tar.')) and isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
            module.reset_running_stats()
            momenta[module] = module.momentum
    loader.set_epoch(EPOCHS)
    seen, sample = 0, None
    try:
        for batch in loader:
            images = batch[0].to(device)
            if sample is None:
                sample = images[:2].clone()
            for module in momenta:
                module.momentum = len(images) / (seen + len(images))
            objective.recalibrate(images)
            seen += len(images)
    finally:
        for module, value in momenta.items():
            module.momentum = value
    if loader.last_fingerprint != expected or sample is None:
        raise ValueError('BN recalibration differs from the epoch-100 TRAIN inputs')
    model.eval()
    return sample


def run(dataset, data_root, weight, output, *, materials_dir, smoke=False, workers=4, device='cuda'):
    """Execute one isolated smoke or full run; a matching rolling checkpoint resumes automatically."""
    out = Path(output)
    weight, data_root, materials_dir = Path(weight), Path(data_root), Path(materials_dir)
    device = torch.device(device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA training requested but CUDA is unavailable')
    with output_lock(out):
        rows = get_splits(data_root, dataset)
        teacher, materials = load_teacher(materials_dir, dataset, rows)
        config = manifest(dataset, 'smoke' if smoke else 'full', device, weight, materials, rows, workers)
        config.update(configuration='D08-crosssham', arm='crosssham', recipe=recipe(),
                      epoch100_input_policy=BN_INPUT_POLICY)
        record = bind_manifest(out, config)
        result_path = out / ('smoke.json' if smoke else 'result.json')
        artifact = out / ('smoke_inference.pth' if smoke else 'model_final.pth')
        if result_path.is_file():
            previous = read_json(result_path)
            if (previous.get('signature') == record['signature'] and artifact.is_file()
                    and file_hash(artifact) == previous.get('weight_sha256')
                    and previous.get('status') == ('smoke_passed' if smoke else 'success')):
                if not smoke:
                    release_completed_run(out)
                print('SKIP verified D08 crosssham', dataset, result_path, flush=True)
                return previous
            if smoke or not (out / 'train_recovery.pth').is_file():
                raise ValueError(f'Invalid saved result in {out}; choose a new output directory')

        random.seed(SEED)
        np.random.seed(SEED)
        torch.manual_seed(SEED)
        if device.type == 'cuda':
            torch.cuda.manual_seed_all(SEED)
            torch.cuda.reset_peak_memory_stats(device)
        native_loader = PairedEpochLoader(rows[0], SIZE, MEAN, STD, SEED, workers=workers,
                                          pin_memory=device.type == 'cuda')
        loader = EndpointInputs(native_loader, out, SIZE)
        model, optimizer, objective = build_training(len(rows[3]), weight, teacher, len(loader), device,
                                                      seed=SEED, crosssham=True)
        del teacher
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_multiplier)
        scaler = torch.amp.GradScaler('cuda', enabled=device.type == 'cuda')
        started = time.monotonic()
        if smoke:
            check = crosssham_smoke_probe(rows[0], objective, device)
            result = smoke_test(rows, loader, model, optimizer, objective, scaler, device, out)
            result['crosssham_probe'] = check
            result['training_seconds'] = time.monotonic() - started
        else:
            average, snapshots, seconds, updates = fit(model, optimizer, objective, loader, scheduler, scaler,
                                                       device, out, record['signature'])
            if snapshots != 41:
                raise ValueError(f'Incomplete average of epochs 60–100: {snapshots} states')
            expected = read_json(out / 'epochs/100.json')['inputs']
            sample = recalibrate(model, objective, average, loader, expected, device)
            peak = torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else 0
            digest, fresh = export(model, sample, len(rows[3]), artifact)
            metrics = retrieval(fresh, rows, device, workers)
            if metrics['valid_queries'] != len(rows[1]):
                raise ValueError('Unexpected valid query count for the rebuilt evaluation split')
            final_rows = get_splits(data_root, dataset)
            _, final_materials = load_teacher(materials_dir, dataset, final_rows)
            if record['train_material'] != final_materials or record['source_sha256'] != source_hashes() or (
                    record['pretraining_sha256'] != file_hash(weight)):
                raise ValueError('Source, pretraining or teacher changed during this run')
            result = dict(status='success', metrics=metrics, training_seconds=seconds, peak_gpu_bytes=peak,
                          endpoint_epoch=EPOCHS, average_snapshots=snapshots, optimizer_updates=updates,
                          amp_skipped=EPOCHS * len(loader) - updates, bn_input_fingerprint=expected,
                          distance='L2 normalized FP32 squared Euclidean', weight_sha256=digest)
            epochs = [read_json(out / 'epochs' / f'{i:03d}.json') for i in range(1, EPOCHS + 1)]
            scheduled = sum(e['scheduled_rows'] for e in epochs)
            eligible = sum(e['eligible_rows'] for e in epochs)
            has_partners = EXPECTED_COUNTS[dataset]['train_multi_camera_classes'] > 0
            if not scheduled or not 0 <= eligible <= scheduled or has_partners != bool(eligible):
                raise ValueError('Cross-camera coverage disagrees with the verified training split')
            result['crosscam_coverage'] = dict(scheduled_rows=scheduled, eligible_rows=eligible,
                                               eligible_fraction=eligible / scheduled)
            print('FINAL crosssham', dataset, ' '.join(f'{k}={metrics[k]:.2f}'
                                                 for k in ('mAP', 'Rank-1', 'Rank-5', 'Rank-10', 'mINP')), flush=True)
        result.update(signature=record['signature'], dataset=dataset, arm='crosssham', seed=SEED)
        atomic_write(result_path, result)
        if not smoke:
            release_completed_run(out)
        return result
