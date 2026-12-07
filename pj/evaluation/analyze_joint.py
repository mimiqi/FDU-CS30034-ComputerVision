"""Audit independent joint runs and summarize paired effects and module use."""
import argparse
import csv
import json
import os
from pathlib import Path
import statistics
import sys

import numpy as np
import torch


def rows(path):
    with Path(path).open() as handle:
        return list(csv.DictReader(handle))


def write_csv(path, values):
    with Path(path).open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(values[0]))
        writer.writeheader()
        writer.writerows(values)


def main(experiment):
    os.umask(0o007)
    experiment = experiment.resolve()
    sys.path.insert(0, str(experiment / 'source'))
    from sr.data import PairedImages
    from sr.utils import file_hash, seed_everything
    from sr_refine.common import check_identity, record
    from sr_refine.models import build
    seed_everything(71)
    torch.set_num_threads(2)
    plan = check_identity(experiment)
    output = experiment / 'reports/diagnostics_20261205'
    output.mkdir(mode=0o2770, exist_ok=True)
    output.chmod(0o2770)
    manifest = json.loads(Path(plan['manifest']).read_text())
    expected_ids = {split: {r['id'] for r in manifest['samples'] if r['split'] == split}
                    for split in ('val', 'test')}
    metrics, audits, scheduled = {}, [], []
    for task in plan['tasks']:
        name = task['name']
        run = experiment / 'runs' / name
        cfg = json.loads((experiment / 'configs' / (name + '.json')).read_text())
        history = rows(run / 'validation.csv')
        best_row = max(history, key=lambda r: float(r['psnr_rgb_db']))
        parent = task.get('parent') or plan['parents'][task['family']]
        assert json.loads((experiment / 'status' / (name + '.json')).read_text())['status'] == 'complete'
        assert file_hash(parent['path']) == parent['sha256']
        selected_path = run / 'checkpoints/best.pt'
        selected_hash = file_hash(selected_path)
        last = torch.load(run / 'checkpoints/last.pt', weights_only=True, map_location='cpu')
        best = torch.load(selected_path, weights_only=True, map_location='cpu')
        for state in (last, best):
            assert state['source_sha256'] == plan['source_sha256']
            assert state['manifest_sha256'] == plan['manifest_sha256']
            assert state['config'] == cfg and state['parent'] == parent
        assert last['step'] == cfg['training']['max_steps']
        assert last['best_step'] == best['step'] == int(best_row['step'])
        for split in ('val', 'test'):
            directory = experiment / 'evaluations' / split / name
            summary = json.loads((directory / 'summary.json').read_text())
            image_rows = rows(directory / 'per_image.csv')
            assert {r['id'] for r in image_rows} == expected_ids[split]
            assert len(image_rows) == len(expected_ids[split])
            assert summary['source_sha256'] == plan['source_sha256']
            assert summary['manifest_sha256'] == plan['manifest_sha256']
            assert summary['checkpoint_sha256'] == selected_hash
            assert summary['checkpoint_step'] == best['step']
            for metric in ('psnr_rgb_db', 'ssim_rgb'):
                assert abs(statistics.mean(float(r[metric]) for r in image_rows) - summary[metric]) < 1e-10
            metrics[task['condition'], split, task['seed']] = {r['id']: r for r in image_rows}
        audits.append(dict(name=name, trained_steps=last['step'], selected_step=best['step'],
                           initial_val=float(history[0]['psnr_rgb_db']), best_val=float(best_row['psnr_rgb_db']),
                           checkpoint_sha256=selected_hash, parent_sha256=parent['sha256']))
        path = run / 'module_diagnostics.csv'
        if path.exists():
            scheduled.extend(dict(name=name, condition=task['condition'], seed=task['seed'], **r) for r in rows(path))
        del last, best
    print('Audited all18 run budgets, checkpoint identities, splits and validation selections', flush=True)

    rng = np.random.default_rng(71)
    seeds = (42, 7, 2026)
    comparisons = [('mean', 'base'), ('global', 'base'), ('spatial', 'base'),
                   ('global', 'mean'), ('spatial', 'global'), ('imdn_local', 'imdn_global')]
    effects, cameras, image_effects = [], [], []
    for condition, reference in comparisons:
        for split in ('val', 'test'):
            ids = sorted(expected_ids[split])
            camera = np.array([metrics[condition, split, seeds[0]][i]['camera'] for i in ids])
            for metric in ('psnr_rgb_db', 'ssim_rgb'):
                values = np.array([[float(metrics[condition, split, s][i][metric])
                                    - float(metrics[reference, split, s][i][metric]) for i in ids] for s in seeds])
                means = values.mean(axis=1)
                averaged = values.mean(axis=0)
                boot = np.zeros(10000)
                for label in sorted(set(camera)):
                    subset = averaged[camera == label]
                    sampled = subset[rng.integers(0, len(subset), size=(10000, len(subset)))]
                    boot += sampled.sum(axis=1) / len(ids)
                    cameras.append(dict(condition=condition, reference=reference, split=split, metric=metric,
                        camera=label, images=len(subset), delta_mean=float(subset.mean()),
                        wins=int((subset > 0).sum())))
                effects.append(dict(condition=condition, reference=reference, split=split, metric=metric,
                    n_seeds=3, delta_seed42=float(means[0]), delta_seed7=float(means[1]),
                    delta_seed2026=float(means[2]), delta_mean=float(means.mean()),
                    delta_sample_sd=float(means.std(ddof=1)), images=len(ids),
                    image_mean_wins=int((averaged > 0).sum()),
                    image_bootstrap_ci_low=float(np.quantile(boot, .025)),
                    image_bootstrap_ci_high=float(np.quantile(boot, .975))))
                if metric == 'psnr_rgb_db':
                    image_effects.extend(dict(condition=condition, reference=reference, split=split,
                        id=i, camera=camera[j], paired_seed_mean=float(averaged[j])) for j, i in enumerate(ids))

    # Selected-weight responses on two fixed validation crops, one per camera.
    # No score on these crops is used for model selection or reported as a full-image metric.
    pairs = PairedImages(plan['manifest'], 'val', plan['data_root'], verify_hashes=False)
    inputs, input_records = [], []
    for sample_id in [plan['visualization_ids']['val'][i] for i in (0, 2)]:
        idx = next(i for i, r in enumerate(pairs.samples) if r['id'] == sample_id)
        lr, _, _ = pairs[idx]
        sample = pairs.samples[idx]
        assert file_hash(pairs.root / sample['lr']) == sample['lr_sha256']
        size = min(256, *lr.shape[-2:])
        top, left = (lr.shape[-2] - size) // 2, (lr.shape[-1] - size) // 2
        inputs.append(lr[None, :, top:top + size, left:left + size])
        input_records.append(dict(id=sample_id, lr_center_crop=[top, left, size, size]))
    activations = []
    with torch.inference_mode():
        for task in plan['tasks']:
            if task['family'] != 'edsr' or task['variant'] == 'base':
                continue
            state = torch.load(experiment / 'runs' / task['name'] / 'checkpoints/best.pt',
                               map_location='cpu', weights_only=True)
            model = build(state['config']['model'], task['variant']).eval()
            model.load_state_dict(state['model'], strict=True)
            for crop, info in zip(inputs, input_records):
                hooks = []
                for position, fusion in model.fusions.items():
                    def capture(module, args, result, position=position):
                        x = args[0]
                        if module.gate is None:
                            weight = x.new_full((1, 1, 1, 1), .5)
                        else:
                            z = module.reduce(x)
                            logits = module.gate(torch.cat((module.local(z), module.context(z)), dim=1))
                            if module.mode == 'global':
                                logits = logits.mean(dim=(-2, -1), keepdim=True)
                            weight = logits.softmax(dim=1)[:, :1]
                        activations.append(dict(name=task['name'], condition=task['condition'], seed=task['seed'],
                            selected_step=state['step'], id=info['id'], position=position,
                            correction_ratio=float((result - x).square().mean().sqrt() / x.square().mean().sqrt()),
                            local_weight_mean=float(weight.mean()), gate_spatial_std=float(weight.std(unbiased=False)),
                            local_weight_q05=float(weight.quantile(.05)), local_weight_q95=float(weight.quantile(.95))))
                    hooks.append(fusion.register_forward_hook(capture))
                model(crop)
                for hook in hooks:
                    hook.remove()
            del model, state
    print('Selected-checkpoint module diagnostics complete on fixed validation crops', flush=True)
    write_csv(output / 'run_audit.csv', audits)
    write_csv(output / 'paired_effects.csv', effects)
    write_csv(output / 'camera_effects.csv', cameras)
    write_csv(output / 'image_effects.csv', image_effects)
    write_csv(output / 'selected_module_activations.csv', activations)
    record(output / 'diagnostics.json', dict(status='audited', analysis_script_sha256=file_hash(__file__),
        source_sha256=plan['source_sha256'], manifest_sha256=plan['manifest_sha256'], runs=audits,
        paired_effects=effects, camera_effects=cameras, selected_module_activations=activations,
        diagnostic_inputs=input_records,
        limitations=['Three EDSR seeds change random backbone/module/crops; three IMDN seeds share fixed official initialization.',
            'Image bootstrap averages paired seed effects per image before stratified resampling; not a confidence interval for training variability.',
            'Selected module responses cover only two fixed256x256LR validation crops, not all full images.',
            'Training module diagnostics are taken before the scheduled optimizer update.',
            'Full-image forward timings are single measurements with concurrent jobs; not a controlled speed benchmark.',
            'Test results are descriptive and do not select the next architecture or hyperparameters.']))

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    displayed = [comparisons[i] for i in (0, 1, 4, 5)]
    labels = ['EDSR mean-base', 'EDSR global-base', 'EDSR spatial-global', 'IMDN local-global']
    for split, axis in zip(('val', 'test'), axes[0]):
        for j, (key, color) in enumerate(zip(('delta_seed42', 'delta_seed7', 'delta_seed2026'), ('#247ba0', '#ed8b2d', '#8662a8'))):
            group = [next(r for r in effects if (r['condition'], r['reference']) == pair
                     and r['split'] == split and r['metric'] == 'psnr_rgb_db') for pair in displayed]
            axis.scatter(np.arange(4) + (j - 1) * .14, [r[key] for r in group], color=color,
                         label=key.removeprefix('delta_'), s=42)
        axis.scatter(np.arange(4), [r['delta_mean'] for r in group], marker='_', s=350, color='black', label='Mean')
        axis.axhline(0, color='#777777', lw=1)
        axis.set_xticks(range(4), labels, rotation=15, ha='right', fontsize=8)
        axis.set_title(('Validation' if split == 'val' else 'Test') + ': paired RGB PSNR change')
        axis.set_ylabel('Delta PSNR (dB)')
        axis.set_ylim(-.032, .038)
        axis.grid(alpha=.2)
    axes[0, 0].legend(fontsize=8, ncol=2)
    for condition, color in [('mean', '#479ba4'), ('global', '#c58e30'), ('spatial', '#ae557a')]:
        history = [r for r in scheduled if r['condition'] == condition]
        steps = sorted({int(r['step']) for r in history})
        groups = [np.array([float(r['correction_ratio']) * 100 for r in history if int(r['step']) == s]) for s in steps]
        axes[1, 0].plot(steps, [a.mean() for a in groups], color=color, label=condition)
        axes[1, 0].fill_between(steps, [a.min() for a in groups], [a.max() for a in groups], color=color, alpha=.1)
    axes[1, 0].set_title('Fusion correction / input RMS: training batches')
    axes[1, 0].set_ylabel('Correction ratio (%)')
    axes[1, 0].legend(fontsize=8)
    history = [r for r in scheduled if r['condition'] == 'spatial']
    steps = sorted({int(r['step']) for r in history})
    groups = [np.array([float(r['gate_spatial_std']) for r in history if int(r['step']) == s]) for s in steps]
    axes[1, 1].plot(steps, [a.mean() for a in groups], color='#ae557a')
    axes[1, 1].fill_between(steps, [a.min() for a in groups], [a.max() for a in groups], color='#ae557a', alpha=.15)
    axes[1, 1].set_title('Spatial gate variation: training batches')
    axes[1, 1].set_ylabel('Spatial std of one branch weight')
    for axis in axes[1]:
        axis.set_xlabel('Training updates')
        axis.grid(alpha=.2)
    fig.savefig(output / 'paired_effects_and_modules.png', dpi=170)
    plt.close(fig)
    destination = Path('/inspurfs/group/mayuexin/chenlx/CGproj/FDU-CS30034-ComputerVision/pj/evaluation/reported') / experiment.name / output.name
    destination.mkdir(mode=0o2770, exist_ok=True)
    destination.chmod(0o2770)
    for file in output.iterdir():
        target = destination / file.name
        target.write_bytes(file.read_bytes())
        target.chmod(0o660)
    print(str(destination), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', type=Path, required=True)
    main(parser.parse_args().experiment)
