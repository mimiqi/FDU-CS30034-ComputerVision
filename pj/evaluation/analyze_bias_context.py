"""Audit the bias/context campaign and compare declared independent controls."""
import argparse
import csv
import hashlib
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
        writer.writeheader(); writer.writerows(values)


def frozen_hash(root):
    combined = hashlib.sha256()
    for name in ('sr', 'sr_refine'):
        digest = hashlib.sha256()
        for path in sorted((root / name).rglob('*.py')):
            digest.update(path.relative_to(root / name).as_posix().encode()); digest.update(path.read_bytes())
        combined.update(name.encode()); combined.update(digest.hexdigest().encode())
    return combined.hexdigest()


def main(experiment):
    os.umask(0o007)
    sys.path.insert(0, str(experiment / 'source'))
    from sr.data import PairedImages
    from sr.utils import file_hash, seed_everything
    from sr_refine.common import check_identity, record
    from sr_refine.models import build
    seed_everything(71)
    torch.set_num_threads(2)
    plan = check_identity(experiment)
    original = Path(plan['tasks'][0]['reference_experiment'])
    old_plan = json.loads((original / 'plan.json').read_text())
    assert frozen_hash(original / 'source') == old_plan['source_sha256']
    output = experiment / 'reports/completion_analysis'
    output.mkdir(mode=0o2770, exist_ok=True); output.chmod(0o2770)
    manifest = json.loads(Path(plan['manifest']).read_text())
    ids = {s: {r['id'] for r in manifest['samples'] if r['split'] == s} for s in ('val', 'test')}
    audits, summaries, measured, tasks = [], [], {}, {}
    old_tasks = [t for t in old_plan['tasks'] if t['family'] == 'edsr']
    for root, group in ((original, old_tasks), (experiment, plan['tasks'])):
        expected_source = old_plan['source_sha256'] if root == original else plan['source_sha256']
        for task in group:
            name = task['name']; key = task['condition'], task['seed']
            tasks[key] = root, task
            checkpoint = root / 'runs' / name / 'checkpoints/best.pt'
            checkpoint_hash = file_hash(checkpoint)
            history = rows(root / 'runs' / name / 'validation.csv')
            selected = max(history, key=lambda r: float(r['psnr_rgb_db']))
            if root == experiment:
                cfg = json.loads((root / 'configs' / (name + '.json')).read_text())
                assert file_hash(root / 'configs' / (name + '.json')) == task['config_template_sha256']
                last = torch.load(root / 'runs' / name / 'checkpoints/last.pt', weights_only=True, map_location='cpu')
                best = torch.load(checkpoint, weights_only=True, map_location='cpu')
                for state in (last, best):
                    assert state['config'] == cfg and state['source_sha256'] == expected_source
                    assert state['manifest_sha256'] == plan['manifest_sha256'] and state['parent'] == task['parent']
                    assert state['module_seed'] == task['module_seed']
                assert last['step'] == 60000 and last['best_step'] == best['step'] == int(selected['step'])
                assert file_hash(task['parent']['path']) == task['parent']['sha256']
                assert task['parent']['type'] == 'random_untrained_backbone' and task['parent']['step'] == 0
                assert json.loads((root / 'status' / (name + '.json')).read_text())['status'] == 'complete'
                for split in ('val', 'test'):
                    reference = original / 'evaluations' / split / task['reference_name'] / 'per_image.csv'
                    assert file_hash(reference) == task['reference_per_image_sha256'][split]
                audits.append(dict(name=name, trained_steps=last['step'], selected_step=best['step'],
                    checkpoint_sha256=checkpoint_hash, parent_sha256=task['parent']['sha256'],
                    module_seed=task['module_seed']))
                del last, best
            for split in ('val', 'test'):
                folder = root / 'evaluations' / split / name
                summary = json.loads((folder / 'summary.json').read_text())
                values = rows(folder / 'per_image.csv')
                assert {r['id'] for r in values} == ids[split] and len(values) == len(ids[split])
                assert summary['checkpoint_sha256'] == checkpoint_hash and summary['checkpoint_step'] == int(selected['step'])
                assert summary['source_sha256'] == expected_source and summary['manifest_sha256'] == plan['manifest_sha256']
                for metric in ('psnr_rgb_db', 'ssim_rgb'):
                    assert abs(statistics.mean(float(r[metric]) for r in values) - summary[metric]) < 1e-10
                measured[task['condition'], task['seed'], split] = {r['id']: r for r in values}
                summaries.append(dict(condition=task['condition'], seed=task['seed'], split=split,
                    selected_step=summary['checkpoint_step'], psnr_rgb_db=summary['psnr_rgb_db'], ssim_rgb=summary['ssim_rgb']))
    # Verify the paired starts independently of the selected checkpoints.
    initial_equivalence = []
    for seed in (42, 7, 2026):
        first = lambda root, name: float(rows(root / 'runs' / name / 'validation.csv')[0]['psnr_rgb_db'])
        narrow = first(experiment, f'edsr_nobias_spatial_d1_seed{seed}')
        old = first(original, f'edsr_spatial_seed{seed}')
        wide = [first(experiment, f'edsr_nobias_{mode}_d2_seed{seed}') for mode in ('mean', 'global', 'spatial')]
        assert narrow == old and wide[0] == wide[1] == wide[2]
        initial_equivalence.append(dict(seed=seed, no_bias_initial_matches_original=True, wide_three_initial_scores_equal=True))
    print('All12budgets and24EDSRcell evaluations audited; paired initial scores match', flush=True)
    comparisons = [('nobias_spatial_d1', 'spatial', 'remove_projection_bias'),
                   ('nobias_spatial_d2', 'nobias_spatial_d1', 'widen_spatial_context'),
                   ('nobias_global_d2', 'nobias_mean_d2', 'global_vs_uniform'),
                   ('nobias_spatial_d2', 'nobias_global_d2', 'spatial_vs_global'),
                   ('nobias_global_d2', 'global', 'combined_bias_context_change'),
                   ('nobias_global_d2', 'base', 'candidate_vs_backbone')]
    rng = np.random.default_rng(71)
    effects, cameras = [], []
    for condition, reference, label in comparisons:
        for split in ('val', 'test'):
            image_ids = sorted(ids[split])
            camera = np.array([measured[condition, 42, split][i]['camera'] for i in image_ids])
            for metric in ('psnr_rgb_db', 'ssim_rgb'):
                values = np.array([[float(measured[condition, seed, split][i][metric]) - float(measured[reference, seed, split][i][metric])
                                    for i in image_ids] for seed in (42, 7, 2026)])
                per_seed = values.mean(1); per_image = values.mean(0); boot = np.zeros(10000)
                for name in sorted(set(camera)):
                    subset = per_image[camera == name]
                    boot += subset[rng.integers(0, len(subset), size=(10000, len(subset)))].sum(1) / len(per_image)
                    cameras.append(dict(contrast=label, split=split, metric=metric, camera=name, images=len(subset),
                        delta_mean=float(subset.mean()), image_wins=int((subset > 0).sum())))
                effects.append(dict(contrast=label, condition=condition, reference=reference, split=split, metric=metric,
                    delta_seed42=float(per_seed[0]), delta_seed7=float(per_seed[1]), delta_seed2026=float(per_seed[2]),
                    delta_mean=float(per_seed.mean()), delta_sample_sd=float(per_seed.std(ddof=1)),
                    image_wins=int((per_image > 0).sum()), images=len(per_image),
                    image_bootstrap_ci_low=float(np.quantile(boot, .025)), image_bootstrap_ci_high=float(np.quantile(boot, .975))))
    print('Paired seed and camera effects complete', flush=True)
    pairs = PairedImages(plan['manifest'], 'val', plan['data_root'], verify_hashes=False)
    inputs, input_records = [], []
    for sample_id in [plan['visualization_ids']['val'][i] for i in (0, 2)]:
        idx = next(i for i, r in enumerate(pairs.samples) if r['id'] == sample_id)
        lr, _, _ = pairs[idx]
        assert file_hash(pairs.root / pairs.samples[idx]['lr']) == pairs.samples[idx]['lr_sha256']
        size = min(256, *lr.shape[-2:]); top, left = (lr.shape[-2] - size) // 2, (lr.shape[-1] - size) // 2
        inputs.append(lr[None, :, top:top + size, left:left + size]); input_records.append(dict(id=sample_id, crop=[top, left, size, size]))
    activations = []
    conditions = ('spatial', 'nobias_spatial_d1', 'nobias_mean_d2', 'nobias_global_d2', 'nobias_spatial_d2')
    with torch.inference_mode():
        for condition in conditions:
            for seed in (42, 7, 2026):
                root, task = tasks[condition, seed]
                state = torch.load(root / 'runs' / task['name'] / 'checkpoints/best.pt', weights_only=True, map_location='cpu')
                model = build(state['config']['model'], state['variant']).eval(); model.load_state_dict(state['model'], strict=True)
                for crop, info in zip(inputs, input_records):
                    handles = []
                    for position, fusion in model.fusions.items():
                        def capture(module, args, result, position=position):
                            correction = result - args[0]
                            centered = correction - correction.mean((-2, -1), keepdim=True)
                            if module.gate is None: spatial_std = 0.
                            else:
                                z = module.reduce(args[0]); logits = module.gate(torch.cat((module.local(z), module.context(z)), 1))
                                if module.mode == 'global': logits = logits.mean((-2, -1), keepdim=True)
                                spatial_std = float(logits.softmax(1)[:, :1].std(unbiased=False))
                            activations.append(dict(condition=condition, seed=seed, id=info['id'], layer=position,
                                correction_ratio=float(correction.square().mean().sqrt() / args[0].square().mean().sqrt()),
                                centered_energy_fraction=float(centered.square().mean() / correction.square().mean()),
                                gate_spatial_std=spatial_std,
                                project_bias_rms=float(module.project.bias.square().mean().sqrt()) if module.project.bias is not None else 0.))
                        handles.append(fusion.register_forward_hook(capture))
                    model(crop)
                    for handle in handles: handle.remove()
                del state, model
    write_csv(output / 'run_audit.csv', audits)
    write_csv(output / 'all_conditions.csv', summaries)
    write_csv(output / 'paired_effects.csv', effects)
    write_csv(output / 'camera_effects.csv', cameras)
    write_csv(output / 'selected_module_responses.csv', activations)
    record(output / 'analysis.json', dict(status='audited', source_sha256=plan['source_sha256'], runs=audits,
        original_source_sha256=old_plan['source_sha256'], script_sha256=file_hash(__file__),
        initial_equivalence=initial_equivalence, paired_effects=effects, camera_effects=cameras,
        module_responses=activations, probe_inputs=input_records,
        limitations=['Three seeds do not establish broad training stability. Image bootstrap measures image-sampling uncertainty after averaging paired seed effects.',
            'Selected module responses cover only two fixed256x256LRvalidation center crops.',
            'Candidate vs old global changes both projection bias and context dilation; no single-factor attribution.',
            'The absent narrow no-bias global condition is the minimal extra control for separating these changes in the global model.',
            'Proposal decisions should use validation and mechanism evidence; test results remain descriptive.']))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
    labels = ['Remove bias\n(spatial)', 'Wider context\n(spatial)', 'Global - mean\n(wide)', 'Spatial - global\n(wide)', 'New - old\nglobal', 'New global\n- base']
    for split, axis in zip(('val', 'test'), axes[0]):
        group = [next(r for r in effects if r['contrast'] == c[2] and r['split'] == split and r['metric'] == 'psnr_rgb_db') for c in comparisons]
        for j, key in enumerate(('delta_seed42', 'delta_seed7', 'delta_seed2026')):
            axis.scatter(np.arange(6) + (j - 1) * .12, [r[key] for r in group], label=key.removeprefix('delta_'), s=35)
        axis.scatter(range(6), [r['delta_mean'] for r in group], color='black', marker='_', s=250)
        axis.axhline(0, color='#777', lw=1); axis.set_xticks(range(6), labels, fontsize=8)
        axis.set_title(split.upper() + ': paired RGB PSNR change'); axis.set_ylabel('Delta PSNR (dB)'); axis.grid(axis='y', alpha=.2)
    axes[0, 0].legend(fontsize=8, ncol=3)
    shown = ('spatial', 'nobias_spatial_d1', 'nobias_global_d2', 'nobias_spatial_d2')
    names = ['Old spatial', 'No-bias\nnarrow spatial', 'No-bias\nwide global', 'No-bias\nwide spatial']
    for col, (metric, scale, title) in enumerate([('centered_energy_fraction', 100, 'Centered correction energy: fixed validation crops'),
                                               ('gate_spatial_std', 1, 'Spatial branch-weight variation: same crops')]):
        means = [statistics.mean(float(r[metric]) * scale for r in activations if r['condition'] == c) for c in shown]
        axes[1, col].bar(range(4), means, color=['#888', '#479ba4', '#c58e30', '#ae557a'])
        for j, c in enumerate(shown):
            values = [float(r[metric]) * scale for r in activations if r['condition'] == c]
            axes[1, col].scatter(np.full(len(values), j), values, color='#333', s=12, alpha=.5)
        axes[1, col].set_xticks(range(4), names, fontsize=8); axes[1, col].set_title(title); axes[1, col].grid(axis='y', alpha=.2)
    axes[1, 0].set_ylabel('Fraction of correction energy (%)')
    axes[1, 1].set_ylabel('Spatial standard deviation')
    fig.savefig(output / 'bias_context_effects.png', dpi=170); plt.close(fig)
    destination = Path('/inspurfs/group/mayuexin/chenlx/CGproj/FDU-CS30034-ComputerVision/pj/evaluation/reported') / experiment.name / 'completion_analysis'
    destination.mkdir(mode=0o2770, exist_ok=True); destination.chmod(0o2770)
    for path in output.iterdir():
        target = destination / path.name; target.write_bytes(path.read_bytes()); target.chmod(0o660)
    print(str(destination), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', type=Path, required=True)
    args = parser.parse_args()
    main(args.experiment.resolve())
