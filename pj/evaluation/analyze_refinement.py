"""Audit the completed cells and diagnose their small effects on fixed val crops."""
import argparse
import csv
import json
import os
from pathlib import Path
import statistics
import sys

import numpy as np
import torch


def read_rows(path):
    with Path(path).open() as handle:
        return list(csv.DictReader(handle))


def write_rows(path, rows):
    with Path(path).open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def rms(tensors):
    size = sum(t.numel() for t in tensors)
    return float(np.sqrt(sum(t.double().square().sum().item() for t in tensors) / size)) if size else None


def main(experiment):
    os.umask(0o007)
    experiment = Path(experiment).resolve()
    sys.path.insert(0, str(experiment / 'source'))
    from sr.data import PairedImages
    from sr.backbones.imdn_block import stdv_channels
    from sr.utils import file_hash, write_json, seed_everything
    from sr_refine.common import check_identity, record
    from sr_refine.models import build, initialize, local_moments
    seed_everything(71)
    torch.set_num_threads(2)
    plan = check_identity(experiment)
    output = experiment / 'reports/diagnostics_20261204'
    output.mkdir(mode=0o2770, exist_ok=True)
    audits, histories, effects, camera_rows = [], [], [], []
    for task in plan['tasks']:
        run = experiment / 'runs' / task['name']
        history = read_rows(run / 'validation.csv')
        best = max(history, key=lambda row: float(row['psnr_rgb_db']))
        state = torch.load(run / 'checkpoints/last.pt', map_location='cpu', weights_only=True)
        expected_cfg = json.loads((experiment / 'configs' / (task['name'] + '.json')).read_text())
        if (state['step'] != 10000 or state['source_sha256'] != plan['source_sha256'] or
                state['manifest_sha256'] != plan['manifest_sha256'] or state['config'] != expected_cfg or
                state['parent'] != plan['parents'][task['family']] or state['best_step'] != int(best['step'])):
            raise ValueError('Run identity/budget/selection mismatch')
        for split, count in (('val', 41), ('test', 100)):
            folder = experiment / 'evaluations' / split / task['name']
            summary = json.loads((folder / 'summary.json').read_text())
            rows = read_rows(folder / 'per_image.csv')
            if (len(rows) != count or summary['checkpoint_step'] != int(best['step']) or
                    summary['checkpoint_sha256'] != file_hash(run / 'checkpoints/best.pt')):
                raise ValueError('Evaluated checkpoint/size mismatch')
            for metric in ('psnr_rgb_db', 'ssim_rgb'):
                if abs(statistics.mean(float(r[metric]) for r in rows) - summary[metric]) > 1e-10:
                    raise ValueError('Per-image mean mismatch')
        audits.append(dict(name=task['name'], trained_steps=state['step'], selected_step=int(best['step']),
            initial_val=float(history[0]['psnr_rgb_db']), selected_val=float(best['psnr_rgb_db']),
            best_after_step0=max(float(r['psnr_rgb_db']) for r in history[1:]),
            final_val=float(history[-1]['psnr_rgb_db'])))
        histories.extend(dict(name=task['name'], family=task['family'], condition=task['condition'],
            seed=task['seed'], step=int(row['step']), psnr_rgb_db=float(row['psnr_rgb_db']),
            delta_vs_own_step0=float(row['psnr_rgb_db']) - float(history[0]['psnr_rgb_db'])) for row in history)
        del state

    rng = np.random.default_rng(71)
    for split in ('val', 'test'):
        deltas = []
        for seed in (43, 2027):
            global_rows = read_rows(experiment / f'evaluations/{split}/imdn_imdn_global_seed{seed}/per_image.csv')
            local = {r['id']: r for r in read_rows(experiment / f'evaluations/{split}/imdn_imdn_local_seed{seed}/per_image.csv')}
            differences = np.array([float(local[r['id']]['psnr_rgb_db']) - float(r['psnr_rgb_db']) for r in global_rows])
            deltas.append(differences)
            effects.append(dict(split=split, seed=str(seed), image_count=len(differences),
                delta_psnr=float(differences.mean()), wins=int((differences > 0).sum()),
                losses=int((differences < 0).sum()), ci_low='', ci_high=''))
            for camera in ('canon', 'nikon'):
                mask = np.array([r['camera'].lower() == camera for r in global_rows])
                camera_rows.append(dict(split=split, seed=seed, camera=camera, image_count=int(mask.sum()),
                                        delta_psnr=float(differences[mask].mean()), wins=int((differences[mask] > 0).sum())))
        # Average paired seed effects per image first. These intervals quantify
        # image-sampling uncertainty, not independent-training uncertainty.
        averaged = np.mean(deltas, axis=0)
        boot = np.zeros(10000)
        for camera in ('canon', 'nikon'):
            mask = np.array([r['camera'].lower() == camera for r in global_rows])
            values = averaged[mask]
            samples = rng.integers(0, len(values), size=(10000, len(values)))
            boot += values[samples].sum(axis=1) / len(averaged)
        interval = np.quantile(boot, (.025, .975))
        effects.append(dict(split=split, seed='mean_of_paired_crop_seeds', image_count=len(averaged),
            delta_psnr=float(averaged.mean()), wins=int((averaged > 0).sum()), losses=int((averaged < 0).sum()),
            ci_low=float(interval[0]), ci_high=float(interval[1])))

    # Two fixed predeclared display IDs (one/camera), 256x256 LR center crops.
    # These forward diagnostics are not replacement evaluation scores.
    ids = [plan['visualization_ids']['val'][i] for i in (0, 2)]
    pairs = PairedImages(plan['manifest'], 'val', plan['data_root'], verify_hashes=False)
    inputs, input_records = [], []
    for sample_id in ids:
        index = next(i for i, row in enumerate(pairs.samples) if row['id'] == sample_id)
        lr, _, _ = pairs[index]
        row = pairs.samples[index]
        if file_hash(pairs.root / row['lr']) != row['lr_sha256']:
            raise ValueError('Diagnostic input changed')
        size = min(256, *lr.shape[-2:])
        top, left = (lr.shape[-2] - size) // 2, (lr.shape[-1] - size) // 2
        inputs.append(lr[None, :, top:top + size, left:left + size])
        input_records.append(dict(id=sample_id, lr_center_crop=[top, left, size, size]))

    fusion_weights, fusion_activations, cca_activations = [], [], []
    with torch.inference_mode():
        for task in plan['tasks']:
            if task['family'] != 'edsr' or task['variant'] == 'base':
                continue
            checkpoint = experiment / 'runs' / task['name'] / 'checkpoints/last.pt'
            state = torch.load(checkpoint, map_location='cpu', weights_only=True)
            parent = torch.load(plan['parents']['edsr']['path'], map_location='cpu', weights_only=True)
            model = initialize(state['config']['model'], task['variant'], parent, plan['module_seed'])
            initial = {k: v.clone() for k, v in model.state_dict().items()}
            model.load_state_dict(state['model'], strict=True)
            model.eval()
            for component in ('reduce', 'local', 'context', 'gate', 'project'):
                keys = [k for k in state['model'] if k.startswith('fusions.') and '.' + component + '.' in k]
                if keys:
                    fusion_weights.append(dict(name=task['name'], component=component,
                        initial_rms=rms([initial[k] for k in keys]), final_rms=rms([state['model'][k] for k in keys]),
                        delta_rms=rms([state['model'][k] - initial[k] for k in keys])))
            for crop, input_record in zip(inputs, input_records):
                hooks = []
                for position, fusion in model.fusions.items():
                    def capture(module, args, result, position=position):
                        x = args[0]
                        compressed = module.reduce(x)
                        local, context = module.local(compressed), module.context(compressed)
                        weights = None
                        if module.gate is not None:
                            logits = module.gate(torch.cat((local, context), dim=1))
                            if module.mode == 'global':
                                logits = logits.mean(dim=(-2, -1), keepdim=True)
                            weights = logits.softmax(dim=1)
                        fusion_activations.append(dict(name=task['name'], id=input_record['id'], position=position,
                            residual_to_input_rms=rms([result - x]) / rms([x]),
                            local_branch_weight_mean=float(weights[:, :1].mean()) if weights is not None else .5,
                            gate_spatial_std=float(weights[:, :1].std(unbiased=False)) if weights is not None else 0.))
                    hooks.append(fusion.register_forward_hook(capture))
                model(crop)
                for hook in hooks:
                    hook.remove()
            del model, state, parent
        for seed in (43, 2027):
            name = f'imdn_imdn_global_seed{seed}'
            state = torch.load(experiment / 'runs' / name / 'checkpoints/best.pt', weights_only=True, map_location='cpu')
            model = build(state['config']['model'], 'imdn').eval()
            model.load_state_dict(state['model'], strict=True)
            for crop, input_record in zip(inputs, input_records):
                def capture(module, args, result):
                    x = args[0]
                    global_attention = module.conv_du(stdv_channels(x) + module.avg_pool(x))
                    mean, std = local_moments(x, 63)
                    local_attention = module.conv_du(mean + std)
                    cca_activations.append(dict(seed=seed, id=input_record['id'],
                        attention_mean_abs_change=float((local_attention - global_attention).abs().mean()),
                        attention_max_abs_change=float((local_attention - global_attention).abs().max()),
                        local_attention_spatial_std=float(local_attention.std(dim=(-2, -1), unbiased=False).mean())))
                hook = model.IMDB6.cca.register_forward_hook(capture)
                model(crop)
                hook.remove()
            del model, state
    write_rows(output / 'run_audit.csv', audits)
    write_rows(output / 'validation_history.csv', histories)
    write_rows(output / 'paired_imdn_effects.csv', effects)
    write_rows(output / 'paired_imdn_by_camera.csv', camera_rows)
    write_rows(output / 'fusion_weight_changes.csv', fusion_weights)
    write_rows(output / 'fusion_activation_diagnostics.csv', fusion_activations)
    write_rows(output / 'cca_activation_diagnostics.csv', cca_activations)
    record(output / 'diagnostics.json', dict(status='measured', source_sha256=plan['source_sha256'],
        analysis_script_sha256=file_hash(__file__), runs=audits, paired_imdn=effects,
        paired_imdn_by_camera=camera_rows, fusion_weights=fusion_weights,
        fusion_activations=fusion_activations, cca_activations=cca_activations,
        diagnostic_inputs=input_records,
        limitations=['Activation probes use only two fixed validation center crops, not whole-image metric evaluation.',
                     'Bootstrap is camera-stratified with10000 image resamples after averaging paired crop seeds per image; not a training-variability confidence interval.',
                     'All EDSR selected step0: identical metrics are fallback to one parent, not evidence of stable new-model gains.',
                     'Fusion activation diagnostics deliberately inspect last10k weights, rather than the step0 selected checkpoints.']))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    colors = {'base': '#444444', 'mean': '#469ba8', 'global': '#cf8d34', 'spatial': '#b85173',
              'imdn_global': '#444444', 'imdn_local': '#158a91'}
    for family, axis in zip(('edsr', 'imdn'), axes):
        conditions = sorted({r['condition'] for r in histories if r['family'] == family})
        for condition in conditions:
            for seed in (43, 2027):
                group = [r for r in histories if r['condition'] == condition and r['seed'] == seed]
                axis.plot([r['step'] for r in group], [r['delta_vs_own_step0'] for r in group],
                    color=colors[condition], linestyle='-' if seed == 43 else '--',
                    label=f'{condition}, crop seed {seed}', linewidth=1.5)
        axis.axhline(0, color='#888888', linestyle=':', linewidth=1)
        axis.set_title(('EDSR: all select the parent' if family == 'edsr' else 'IMDN: nearly overlapping continuations'))
        axis.set_xlabel('Additional training updates')
        axis.set_ylabel('Validation PSNR change from own step 0 (dB)')
        axis.grid(alpha=.2)
        axis.legend(fontsize=7, ncol=2 if family == 'edsr' else 1)
    fig.savefig(output / 'validation_effects.png', dpi=180)
    plt.close(fig)
    print(json.dumps(dict(output=str(output), runs=len(audits), effects=effects,
                          fusion_activations=fusion_activations, cca_activations=cca_activations), ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', type=Path, required=True)
    args = parser.parse_args()
    main(args.experiment)
