"""Validation-only, fixed-weight interventions on frozen EDSR spatial gates."""
import argparse
import csv
import fcntl
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import statistics
import sys
import traceback
import types

import numpy as np
import torch
from torch.nn import functional as F

MODES = ('native', 'uniform', 'global')
REGIONS = ('flat', 'edge', 'texture')


def read_rows(path):
    with Path(path).open() as handle:
        return list(csv.DictReader(handle))


def write_rows(path, values):
    with Path(path).open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(values[0]))
        writer.writeheader()
        writer.writerows(values)


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def state_hash(model):
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def install_intervention(model, mode):
    if mode not in MODES:
        raise ValueError('Unknown intervention')
    for fusion in model.fusions.values():
        if not hasattr(fusion, '_original_fuse'):
            fusion._original_fuse = fusion.fuse
        fusion.intervention_mode = mode

        def fuse(module, local, context):
            if module.intervention_mode == 'native':
                return module._original_fuse(local, context)
            if module.intervention_mode == 'uniform':
                return (local + context) * .5
            logits = module.gate(torch.cat((local, context), dim=1)).mean(dim=(-2, -1), keepdim=True)
            weights = logits.softmax(dim=1)
            return weights[:, :1] * local + weights[:, 1:] * context
        fusion.fuse = types.MethodType(fuse, fusion)


def region_labels(hr):
    """HR-only masks: lowest40% activity, then coherence>=0.6 separates edges.

    Quantiles are computed independently per image using a fixed rule. All
    interventions and seeds share exactly the same masks for that image.
    """
    gray = (hr * hr.new_tensor([.299, .587, .114])[:, None, None]).sum(0)[None, None]
    kernel = hr.new_tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]])[None, None] / 8
    padded = F.pad(gray, (1, 1, 1, 1), mode='reflect')
    gx = F.conv2d(padded, kernel)
    gy = F.conv2d(padded, kernel.transpose(-1, -2))
    def average(value):
        return F.avg_pool2d(F.pad(value, (7, 7, 7, 7), mode='reflect'), 15, stride=1)
    xx, yy, xy = average(gx.square()), average(gy.square()), average(gx * gy)
    activity = (xx + yy)[0, 0]
    coherence = (((xx - yy).square() + 4 * xy.square()).sqrt() / (xx + yy).clamp_min(1e-12))[0, 0]
    threshold = torch.quantile(activity, .4)
    labels = torch.full(activity.shape, 2, dtype=torch.uint8)
    labels[coherence >= .6] = 1
    labels[activity <= threshold] = 0
    return labels


def region_scores(prediction, hr, labels):
    error = (prediction.double().clamp(0, 1) - hr.double()).square().mean(0)
    result = []
    for index, region in enumerate(REGIONS):
        mask = labels == index
        count = int(mask.sum())
        sse = float(error[mask].sum()) if count else 0.
        mse = sse / count if count else None
        result.append(dict(region=region, pixels=count, sse_rgb_mean=sse,
            mse_rgb=mse, psnr_rgb_db=(-10 * math.log10(mse) if mse else ('Infinity' if count else ''))))
    return result


def identity(experiment):
    plan = json.loads((experiment / 'plan.json').read_text())
    sys.path.insert(0, str(Path(plan['parent_experiment']) / 'source'))
    from sr_refine.common import check_identity
    from sr.utils import file_hash
    parent = check_identity(plan['parent_experiment'])
    if parent['source_sha256'] != plan['parent_source_sha256']:
        raise ValueError('Parent frozen source changed')
    if file_hash(__file__) != plan['analysis_script_sha256']:
        raise ValueError('Intervention script changed')
    return plan, parent


def prepare_masks(experiment):
    from PIL import Image
    plan, parent = identity(experiment)
    from sr.data import PairedImages
    from sr.utils import file_hash, write_json
    pairs = PairedImages(parent['manifest'], 'val', parent['data_root'])
    fingerprints = []
    for index in range(len(pairs)):
        _, hr, sample_id = pairs[index]
        labels = region_labels(hr)
        destination = experiment / 'masks' / (sample_id + '.png')
        destination.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(labels.numpy()).save(destination)
        fingerprints.append(dict(id=sample_id, path=str(destination), sha256=file_hash(destination),
            counts=[int((labels == i).sum()) for i in range(3)]))
    write_json(experiment / 'mask_manifest.json', dict(status='complete', masks=fingerprints,
        rule=plan['region_rule'], image_count=len(fingerprints), source_split='val'))
    print('Prepared41 shared validation-only region masks', flush=True)


def worker(experiment, seed):
    from PIL import Image
    plan, parent = identity(experiment)
    from sr.data import PairedImages
    from sr.metrics import rgb_metrics, metric_description
    from sr.utils import file_hash, seed_everything, write_json, environment
    from sr_refine.models import build
    lane = plan['lanes'][str(seed)]
    adapter = load_module(plan['preflight_adapter'], 'allocation_preflight')
    status = experiment / 'status' / f'seed{seed}.json'
    lease_root = Path(plan['gpu_lease_directory'])
    with (experiment / 'status' / f'seed{seed}.lock').open('a') as local_lock, (
            lease_root / ('gpu_' + lane['gpu'] + '.lock')).open('a') as gpu_lock:
        fcntl.flock(local_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(gpu_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            if os.environ.get('CUDA_VISIBLE_DEVICES') != lane['gpu']:
                raise ValueError('Wrong CUDA restriction')
            if file_hash(plan['preflight_adapter']) != plan['preflight_adapter_sha256']:
                raise ValueError('Preflight adapter changed')
            write_json(experiment / 'probes' / f'seed{seed}_preflight.json', adapter.preflight(lane))
            seed_everything(0)
            checkpoint = Path(plan['checkpoints'][str(seed)]['path'])
            if file_hash(checkpoint) != plan['checkpoints'][str(seed)]['sha256']:
                raise ValueError('Selected checkpoint changed')
            state = torch.load(checkpoint, weights_only=True, map_location='cpu')
            if state['variant'] != 'spatial' or state['source_sha256'] != parent['source_sha256']:
                raise ValueError('Expected frozen selected spatial checkpoint')
            model = build(state['config']['model'], 'spatial').eval()
            model.load_state_dict(state['model'], strict=True)
            parameter_hash = state_hash(model)
            model = model.cuda()
            pairs = PairedImages(parent['manifest'], 'val', parent['data_root'])
            masks = {r['id']: r for r in json.loads((experiment / 'mask_manifest.json').read_text())['masks']}
            reference_name = plan['checkpoints'][str(seed)].get('reference_name', f'edsr_spatial_seed{seed}')
            reference = {r['id']: r for r in read_rows(Path(plan['parent_experiment']) /
                         'evaluations/val' / reference_name / 'per_image.csv')}
            selected = set(parent['visualization_ids']['val'])
            output = experiment / 'results' / f'seed{seed}'
            output.mkdir(parents=True, exist_ok=True)
            collected = {mode: [] for mode in MODES}
            regional, responses = [], []
            with torch.inference_mode():
                for index in range(len(pairs)):
                    lr, hr, sample_id = pairs[index]
                    if file_hash(masks[sample_id]['path']) != masks[sample_id]['sha256']:
                        raise ValueError('Shared region mask changed')
                    labels = torch.from_numpy(np.array(Image.open(masks[sample_id]['path']), copy=True))
                    batch = lr[None].cuda()
                    native = None
                    for mode in MODES:
                        install_intervention(model, mode)
                        write_json(status, dict(status='running', seed=seed, image_index=index, mode=mode, id=sample_id))
                        prediction = model(batch)[0].float().cpu()
                        scores = rgb_metrics(prediction, hr, state['config']['evaluation'])
                        if mode == 'native':
                            native = prediction.clamp(0, 1)
                            if (abs(scores['psnr_rgb_db'] - float(reference[sample_id]['psnr_rgb_db'])) > 1e-6
                                    or abs(scores['ssim_rgb'] - float(reference[sample_id]['ssim_rgb'])) > 1e-8):
                                raise ValueError('Native inference does not reproduce published validation')
                        difference = prediction.clamp(0, 1) - native
                        collected[mode].append(dict(seed=seed, mode=mode, id=sample_id,
                            camera=pairs.samples[index]['camera'], **scores,
                            sr_mae_vs_native=float(difference.abs().mean()),
                            sr_max_abs_vs_native=float(difference.abs().max())))
                        regional.extend(dict(seed=seed, mode=mode, id=sample_id, camera=pairs.samples[index]['camera'], **r)
                                        for r in region_scores(prediction, hr, labels))
                        if sample_id in selected:
                            path = output / 'images' / mode / (sample_id + '.png')
                            path.parent.mkdir(parents=True, exist_ok=True)
                            Image.fromarray((prediction.clamp(0, 1).permute(1, 2, 0).numpy() * 255).round().astype('uint8')).save(path)
                    if sample_id in selected:
                        maps = {}
                        hooks = []
                        install_intervention(model, 'native')
                        for position, fusion in model.fusions.items():
                            def capture(module, args, result, position=position):
                                x = args[0]
                                z = module.reduce(x)
                                weights = module.gate(torch.cat((module.local(z), module.context(z)), dim=1)).softmax(1)[:, :1]
                                maps['layer' + position] = weights[0, 0].cpu().numpy()
                                responses.append(dict(seed=seed, id=sample_id, position=position,
                                    weight_mean=float(weights.mean()), weight_spatial_std=float(weights.std(unbiased=False)),
                                    correction_ratio=float((result - x).square().mean().sqrt() / x.square().mean().sqrt())))
                            hooks.append(fusion.register_forward_hook(capture))
                        model(batch)
                        for hook in hooks:
                            hook.remove()
                        path = output / 'gate_maps' / (sample_id + '.npz')
                        path.parent.mkdir(parents=True, exist_ok=True)
                        np.savez_compressed(path, **maps)
                    print(seed, index + 1, sample_id, flush=True)
            if parameter_hash != state_hash(model) or file_hash(checkpoint) != plan['checkpoints'][str(seed)]['sha256']:
                raise ValueError('Intervention modified model weights')
            summaries = []
            for mode, values in collected.items():
                write_rows(output / (mode + '_per_image.csv'), values)
                summaries.append(dict(seed=seed, mode=mode, image_count=len(values),
                    psnr_rgb_db=statistics.mean(r['psnr_rgb_db'] for r in values),
                    ssim_rgb=statistics.mean(r['ssim_rgb'] for r in values),
                    sr_mae_vs_native=statistics.mean(r['sr_mae_vs_native'] for r in values)))
            write_rows(output / 'regional.csv', regional)
            write_rows(output / 'gate_responses.csv', responses)
            write_json(output / 'summary.json', dict(status='complete', summaries=summaries,
                checkpoint_sha256=file_hash(checkpoint), checkpoint_step=state['step'],
                model_state_sha256_before_and_after=parameter_hash, source_sha256=parent['source_sha256'],
                analysis_script_sha256=file_hash(__file__), protocol=metric_description(state['config']['evaluation']),
                environment=environment(torch.device('cuda')), split='val', training_updates=0,
                native_matches_published=True, full_image=True, tiling=False))
            write_json(status, dict(status='complete', seed=seed, image_count=len(pairs)))
        except BaseException:
            write_json(status, dict(status='failed', seed=seed, traceback=traceback.format_exc()))
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', required=True, type=Path)
    parser.add_argument('--prepare-masks', action='store_true')
    parser.add_argument('--seed', type=int, choices=(42, 7, 2026))
    args = parser.parse_args()
    os.umask(0o007)
    torch.set_num_threads(2)
    if args.prepare_masks:
        prepare_masks(args.experiment.resolve())
    elif args.seed is not None:
        worker(args.experiment.resolve(), args.seed)
    else:
        parser.error('Choose --prepare-masks or --seed')


if __name__ == '__main__':
    main()
