"""Summarize completed validation interventions without touching test data."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import statistics

import numpy as np


def rows(path):
    with Path(path).open() as handle:
        return list(csv.DictReader(handle))


def csv_file(path, values):
    with Path(path).open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(values[0]))
        writer.writeheader(); writer.writerows(values)


def main(experiment):
    os.umask(0o007)
    plan = json.loads((experiment / 'plan.json').read_text())
    parent = json.loads((Path(plan['parent_experiment']) / 'plan.json').read_text())
    output = experiment / 'reports'
    summaries, per_image, regional, responses = [], [], [], []
    for seed in (42, 7, 2026):
        state = json.loads((experiment / 'status' / f'seed{seed}.json').read_text())
        assert state['status'] == 'complete'
        directory = experiment / 'results' / f'seed{seed}'
        measured = json.loads((directory / 'summary.json').read_text())
        assert measured['split'] == 'val' and measured['training_updates'] == 0 and measured['native_matches_published']
        summaries.extend(measured['summaries'])
        for mode in ('native', 'uniform', 'global'):
            group = rows(directory / (mode + '_per_image.csv'))
            assert len(group) == 41 and len({r['id'] for r in group}) == 41
            per_image.extend(group)
        regional.extend(rows(directory / 'regional.csv'))
        responses.extend(rows(directory / 'gate_responses.csv'))
    effects, regions = [], []
    for seed in (42, 7, 2026):
        reference = {r['id']: r for r in per_image if int(r['seed']) == seed and r['mode'] == 'native'}
        for mode in ('uniform', 'global'):
            group = [r for r in per_image if int(r['seed']) == seed and r['mode'] == mode]
            differences = [float(r['psnr_rgb_db']) - float(reference[r['id']]['psnr_rgb_db']) for r in group]
            effects.append(dict(seed=seed, mode=mode, images=41, delta_psnr=statistics.mean(differences),
                delta_ssim=statistics.mean(float(r['ssim_rgb']) - float(reference[r['id']]['ssim_rgb']) for r in group),
                mean_abs_image_delta_psnr=statistics.mean(abs(v) for v in differences),
                sr_mae_vs_native=statistics.mean(float(r['sr_mae_vs_native']) for r in group),
                image_wins=sum(v > 0 for v in differences)))
            for region in ('flat', 'edge', 'texture'):
                base = [r for r in regional if int(r['seed']) == seed and r['mode'] == 'native' and r['region'] == region]
                alternate = [r for r in regional if int(r['seed']) == seed and r['mode'] == mode and r['region'] == region]
                assert sum(int(r['pixels']) for r in base) == sum(int(r['pixels']) for r in alternate)
                base_error = sum(float(r['sse_rgb_mean']) for r in base)
                alternate_error = sum(float(r['sse_rgb_mean']) for r in alternate)
                regions.append(dict(seed=seed, mode=mode, region=region,
                    pixels=sum(int(r['pixels']) for r in base),
                    relative_pooled_mse_change=alternate_error / base_error - 1,
                    pooled_psnr_change=-10 * np.log10(alternate_error / base_error)))
    global_effects = [r for r in effects if r['mode'] == 'global']
    global_regions = [r for r in regions if r['mode'] == 'global']
    rule = plan['weak_spatial_dependency_rule']
    observed = dict(max_seed_abs_mean_global_minus_native_psnr_db=max(abs(r['delta_psnr']) for r in global_effects),
        mean_abs_per_image_global_minus_native_psnr_db=statistics.mean(r['mean_abs_image_delta_psnr'] for r in global_effects),
        max_region_abs_pooled_mse_relative_change=max(abs(statistics.mean(r['relative_pooled_mse_change'] for r in global_regions if r['region'] == name)) for name in ('flat', 'edge', 'texture')))
    weak = all(observed[k] <= rule[k] for k in rule)
    aggregate = []
    for mode in ('native', 'uniform', 'global'):
        group = [r for r in summaries if r['mode'] == mode]
        aggregate.append(dict(mode=mode, seeds=3, psnr_mean=statistics.mean(r['psnr_rgb_db'] for r in group),
            psnr_sample_sd=statistics.stdev(r['psnr_rgb_db'] for r in group),
            ssim_mean=statistics.mean(r['ssim_rgb'] for r in group),
            sr_mae_vs_native_255=255 * statistics.mean(r['sr_mae_vs_native'] for r in group)))
    result = dict(status='complete', split='val', images_per_cell=41, cells=9, training_updates=0,
        native_matches_previous_validation=True, weights_unchanged=True, test_used=False,
        aggregate=aggregate, seed_effects=effects, regional_effects=regions,
        weak_dependency_rule=rule, observed=observed, weak_spatial_dependency=weak,
        interpretation='Rule is an operational triage threshold, not a significance test or proof that spatial selection cannot help.',
        report_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        limitations=['Fixed-weight intervention measures model reliance, not the outcome of independently training each architecture.',
            'Regions use shared HR-only masks: per-image40% low-activity pixels, then coherence0.6 separates edges and textures.',
            'Regional effects use pooled RGB MSE over pixels within each seed; overall PSNR uses unweighted image means.',
            'Display PNGs are uint8; metrics use full-precision clipped RGB before quantization.',
            'Gate-map examples are the predeclared validation cases, not selected by observed benefit.'])
    csv_file(output / 'comparison.csv', summaries)
    csv_file(output / 'per_image.csv', per_image)
    csv_file(output / 'per_region.csv', regional)
    csv_file(output / 'paired_effects.csv', effects)
    csv_file(output / 'regional_effects.csv', regions)
    csv_file(output / 'gate_responses.csv', responses)
    (output / 'analysis.json').write_text(json.dumps(result, indent=2) + '\n')

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PIL import Image
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    for j, seed in enumerate((42, 7, 2026)):
        group = [next(r for r in effects if r['seed'] == seed and r['mode'] == mode) for mode in ('uniform', 'global')]
        axes[0].scatter(np.arange(2) + (j - 1) * .12, [r['delta_psnr'] for r in group], label=f'seed{seed}', s=45)
    axes[0].set_xticks([0, 1], ['Uniform - native', 'Global - native'])
    axes[0].set_ylabel('Validation RGB PSNR change (dB)')
    axes[0].set_title('Same weights, changed gate aggregation')
    axes[0].legend(fontsize=8)
    for j, mode in enumerate(('uniform', 'global')):
        means = [statistics.mean(r['relative_pooled_mse_change'] * 100 for r in regions if r['mode'] == mode and r['region'] == region) for region in ('flat', 'edge', 'texture')]
        axes[1].bar(np.arange(3) + (j - .5) * .32, means, width=.32, label=mode)
    axes[1].set_xticks(range(3), ['Flat', 'Edge', 'Texture'])
    axes[1].set_ylabel('Pooled RGB MSE change (%)')
    axes[1].set_title('Shared HR-defined regions; lower is better')
    axes[1].legend(fontsize=8)
    for axis in axes:
        axis.axhline(0, color='#777', lw=1); axis.grid(axis='y', alpha=.2)
    fig.savefig(output / 'gate_intervention_effects.png', dpi=180)
    plt.close(fig)

    selected = [parent['visualization_ids']['val'][i] for i in (0, 2)]
    fig, axes = plt.subplots(4, 3, figsize=(11, 12), constrained_layout=True)
    for row, (sample_id, position) in enumerate((i, p) for i in selected for p in ('8', '16')):
        for col, seed in enumerate((42, 7, 2026)):
            with np.load(experiment / 'results' / f'seed{seed}' / 'gate_maps' / (sample_id + '.npz')) as archive:
                values = archive['layer' + position]
            axis = axes[row, col]
            shown = axis.imshow(values - values.mean(), cmap='coolwarm', vmin=-.02, vmax=.02)
            axis.set_title(f"{Path(sample_id).name}, layer{position}, seed{seed}\nmean={values.mean():.4f}, std={values.std():.4f}", fontsize=9)
            axis.axis('off')
    fig.colorbar(shown, ax=axes.ravel().tolist(), fraction=.025, label='Branch weight - own image mean (fixed scale)')
    fig.savefig(output / 'native_gate_maps.png', dpi=150)
    plt.close(fig)

    manifest = json.loads(Path(parent['manifest']).read_text())
    samples = {s['id']: s for s in manifest['samples'] if s['split'] == 'val'}
    fig, axes = plt.subplots(2, 4, figsize=(12, 6.5), constrained_layout=True)
    for row, sample_id in enumerate(selected):
        hr = Image.open(Path(parent['data_root']) / samples[sample_id]['hr']).convert('RGB')
        width, height = hr.size
        size = min(256, width, height)
        left, top = (width - size) // 2, (height - size) // 2
        crop = (left, top, left + size, top + size)
        for col, mode in enumerate(('HR', 'native', 'uniform', 'global')):
            image = hr if mode == 'HR' else Image.open(experiment / 'results/seed42/images' / mode / (sample_id + '.png'))
            axes[row, col].imshow(image.crop(crop)); axes[row, col].axis('off')
            axes[row, col].set_title(f'{Path(sample_id).name}: {mode}', fontsize=9)
    fig.suptitle('Fixed validation center crops, seed42; display PNGs only', fontsize=11)
    fig.savefig(output / 'fixed_validation_crops.png', dpi=160)
    plt.close(fig)
    destination = Path('/inspurfs/group/mayuexin/chenlx/CGproj/FDU-CS30034-ComputerVision/pj/evaluation/reported') / experiment.name
    destination.mkdir(mode=0o2770, exist_ok=True)
    destination.chmod(0o2770)
    for path in output.iterdir():
        target = destination / path.name
        target.write_bytes(path.read_bytes()); target.chmod(0o660)
    (destination / 'plan.json').write_bytes((experiment / 'plan.json').read_bytes())
    (destination / 'artifacts.json').write_text(json.dumps(dict(status='complete', experiment=str(experiment),
        full_per_image_and_regional_rows=str(experiment / 'results'), masks=str(experiment / 'mask_manifest.json'),
        figures=str(destination), split='val', training_updates=0), indent=2) + '\n')
    print(json.dumps(dict(aggregate=aggregate, seed_effects=effects, observed=observed, weak_spatial_dependency=weak), indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', type=Path, required=True)
    main(parser.parse_args().experiment.resolve())
