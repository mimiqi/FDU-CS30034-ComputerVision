"""Audit and summarize the fixed-source scratch-training review."""
import argparse
import csv
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

PJ = Path(__file__).resolve().parents[1]
ROOT = PJ.parent.parent
ORIGINAL = ROOT / 'outputs/xiangfeng/realsr_v3_x2_20261202'
REVIEW = ROOT / 'outputs/xiangfeng/realsr_v3_x2_review_20261202'
SOURCE = '979b16519a0d83c04e7fd0114f2e9c680a34b33c7949b1a8cf9b58fac667a46e'


def read_csv(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def plot_controls(output, rows, histories):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout='constrained')

    def curve(axis, name, label, style='-'):
        if name not in histories:
            return
        data = [r for r in histories[name] if int(r['step']) > 0]
        axis.plot([int(r['step']) for r in data], [float(r['psnr_rgb_db']) for r in data],
                  style, label=label, linewidth=1.5)

    for model in ('edsr', 'imdn'):
        curve(axes[0, 0], model + '_seed42', model.upper() + ' lr=1e-4')
        curve(axes[0, 0], model + '_lr2e4_seed42', model.upper() + ' lr=2e-4', '--')
        curve(axes[1, 0], model + '_seed42', model.upper() + ' 20k schedule')
        curve(axes[1, 0], model + '_60k_seed42', model.upper() + ' 60k schedule', '--')
    for name, label in [('edsr_seed42', 'EDSR 16 blocks'), ('edsr_7blocks_seed42', 'EDSR 7 blocks'),
                        ('imdn_seed42', 'IMDN')]:
        record = next((r for r in rows if r['name'] == name and r['status'] == 'complete'), None)
        if record:
            x, y = record['parameters'] / 1e6, record['val_psnr']
            axes[0, 1].scatter([x], [y], s=55)
            axes[0, 1].annotate(label, (x, y), xytext=(5, 8), textcoords='offset points')
    curve(axes[1, 1], 'swinir_light_scratch_seed42', 'SwinIR-light scratch')
    original_swin = ORIGINAL / 'runs/swinir_light/validation.csv'
    if original_swin.exists():
        data = [r for r in read_csv(original_swin) if int(r['step']) > 0]
        axes[1, 1].plot([int(r['step']) for r in data], [float(r['psnr_rgb_db']) for r in data],
                        label='SwinIR-light official initialization', linewidth=1.5)
    titles = ['Learning-rate sensitivity | seed42', 'Capacity diagnostic | seed42, 20k',
              'Training budget + cosine horizon | seed42', 'Initialization | seed42, 20k']
    for axis, title in zip(axes.flat, titles):
        axis.set(title=title, ylabel='Validation RGB PSNR (dB)')
        axis.grid(alpha=.2)
    axes[0, 1].set_xlabel('Parameters (millions); changing blocks also changes depth')
    axes[0, 1].margins(x=.25, y=.35)
    for axis in (axes[0, 0], axes[1, 0], axes[1, 1]):
        axis.set_xlabel('Optimizer steps')
        axis.legend(fontsize=8)
        ticks = [0, 15000, 30000, 45000, 60000] if axis is axes[1, 0] else [0, 5000, 10000, 15000, 20000]
        axis.set_xticks(ticks, ['0'] + [str(t // 1000) + 'k' for t in ticks[1:]])
    fig.suptitle('RealSR fixed split | FP32 | LR64, batch8, L1 | Completed runs only')
    fig.savefig(output / 'ablation_review.png', dpi=160)
    fig.savefig(output / 'ablation_review.pdf')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--require-complete', action='store_true')
    parser.add_argument('--watch', action='store_true', help='Update on completed cells; stop after all declared runs')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    plan = json.loads((REVIEW / 'plan.json').read_text())
    if args.watch:
        started, previous_count = time.monotonic(), -1
        status_path = REVIEW / 'status/report_publisher.json'
        while True:
            lanes = [json.loads(p.read_text()) for p in (REVIEW / 'status').glob('lane_*.json')]
            if any(s['status'] == 'failed' for s in lanes):
                status_path.write_text(json.dumps({'status': 'failed', 'reason': 'A review lane failed; inspect its trace.'}) + '\n')
                raise RuntimeError('A review lane failed')
            states = [REVIEW / 'status' / (t['name'] + '.json') for t in plan['tasks']]
            completed = sum(p.exists() and json.loads(p.read_text())['status'] == 'complete' for p in states)
            done = completed == len(states)
            if completed != previous_count:
                command = [sys.executable, '-B', str(Path(__file__).resolve()), '--output', str(args.output)]
                if done:
                    command.append('--require-complete')
                subprocess.run(command, check=True)
                previous_count = completed
            status_path.write_text(json.dumps({'status': 'complete' if done else 'watching', 'completed_new_runs': completed,
                'declared_new_runs': len(states), 'output': str(args.output),
                'updated_hong_kong': datetime.now(ZoneInfo('Asia/Hong_Kong')).isoformat()}) + '\n')
            if done:
                return
            if time.monotonic() - started > 12 * 3600:
                raise TimeoutError('Review report watcher exceeded twelve hours')
            time.sleep(30)
    manifest = json.loads(Path(plan['manifest']).read_text())
    expected = {split: {r['id'] for r in manifest['samples'] if r['split'] == split} for split in ('val', 'test')}
    records = [dict(name='edsr_seed42', variant='base', seed=42, purpose='paired_seed',
                    root=ORIGINAL, run_name='base', evaluation_name='edsr_retrained'),
               dict(name='imdn_seed42', variant='imdn', seed=42, purpose='paired_seed',
                    root=ORIGINAL, run_name='imdn_scratch', evaluation_name='imdn_scratch')]
    records += [dict(**t, root=REVIEW, run_name=t['name'], evaluation_name=t['name']) for t in plan['tasks']]
    rows, artifacts, seed_values, curves, histories = [], {}, {}, {}, {}
    common_protocol = None
    for record in records:
        name, root = record['name'], record['root']
        run = root / 'runs' / record['run_name']
        train_cfg = root / 'configs' / (name + '.json') if root == REVIEW else run / 'config.json'
        cfg = json.loads(train_cfg.read_text())
        row = dict(name=name, variant=record['variant'], seed=record['seed'], purpose=record['purpose'],
                   max_steps=cfg['training']['max_steps'], learning_rate=cfg['training']['learning_rate'],
                   parameters=None, selected_step=None, val_psnr=None, val_ssim=None,
                   test_psnr=None, test_ssim=None, status='in_progress')
        summaries = {split: root / 'evaluations' / split / record['evaluation_name'] / 'summary.json'
                     for split in ('val', 'test')}
        if all(path.exists() for path in summaries.values()):
            data = {split: json.loads(path.read_text()) for split, path in summaries.items()}
            validation = read_csv(run / 'validation.csv')
            best = max(validation, key=lambda r: float(r['psnr_rgb_db']))
            assert int(read_csv(run / 'train.csv')[-1]['step']) == cfg['training']['max_steps']
            for split, summary in data.items():
                assert summary['manifest_sha256'] == plan['manifest_sha256']
                assert summary['training_source_sha256'] == SOURCE
                assert summary['checkpoint_step'] == int(best['step'])
                assert summary['seed'] == cfg['training']['seed']
                assert summary['initialization'] == {'type': 'random'}
                assert summary['training_policy'] == {k: v for k, v in cfg['training'].items() if k != 'seed'}
                if common_protocol is None:
                    common_protocol = summary['protocol']
                assert summary['protocol'] == common_protocol
                scores = read_csv(summaries[split].with_name('per_image.csv'))
                assert len(scores) == len(expected[split]) and {s['id'] for s in scores} == expected[split]
                for metric in ('psnr_rgb_db', 'ssim_rgb'):
                    values = [float(s[metric]) for s in scores]
                    assert all(math.isfinite(v) for v in values)
                    assert abs(statistics.mean(values) - summary[metric]) < 1e-10
                row[split + '_psnr'], row[split + '_ssim'] = summary['psnr_rgb_db'], summary['ssim_rgb']
            assert abs(row['val_psnr'] - float(best['psnr_rgb_db'])) < 1e-10
            checkpoint = run / 'checkpoints/best.pt'
            assert digest(checkpoint) == data['test']['checkpoint_sha256'] == data['val']['checkpoint_sha256']
            row.update(status='complete', parameters=data['test']['parameters'], selected_step=int(best['step']))
            histories[name] = validation
            artifacts[name] = dict(run=str(run), checkpoint=str(checkpoint), checkpoint_sha256=digest(checkpoint))
            destination = args.output / 'records' / name
            destination.mkdir(parents=True, exist_ok=True)
            for filename in ('train.csv', 'validation.csv', 'config.json', 'environment.json'):
                shutil.copyfile(run / filename, destination / filename)
            for split, path in summaries.items():
                (destination / split).mkdir(exist_ok=True)
                shutil.copyfile(path, destination / split / 'summary.json')
                shutil.copyfile(path.with_name('per_image.csv'), destination / split / 'per_image.csv')
            if record['purpose'] == 'paired_seed':
                seed_values[(record['variant'], record['seed'])] = row
                curves[(record['variant'], record['seed'])] = dict(val=validation, train=read_csv(run / 'train.csv'))
        rows.append(row)
    complete = all(r['status'] == 'complete' for r in rows)
    if args.require_complete and not complete:
        raise RuntimeError('At least one predeclared review run is incomplete')
    write_csv(args.output / 'comparison.csv', rows)
    paired = [dict(seed=seed, edsr_test_psnr=seed_values[('base', seed)]['test_psnr'],
                   imdn_test_psnr=seed_values[('imdn', seed)]['test_psnr'],
                   edsr_minus_imdn_db=seed_values[('base', seed)]['test_psnr'] - seed_values[('imdn', seed)]['test_psnr'])
              for seed in (42, 7, 2026) if ('base', seed) in seed_values and ('imdn', seed) in seed_values]
    seed_summary = {}
    if len(paired) == 3:
        for variant in ('base', 'imdn'):
            scores = [seed_values[(variant, seed)]['test_psnr'] for seed in (42, 7, 2026)]
            ssims = [seed_values[(variant, seed)]['test_ssim'] for seed in (42, 7, 2026)]
            seed_summary[variant] = dict(psnr_mean=statistics.mean(scores), psnr_seed_sample_sd=statistics.stdev(scores),
                ssim_mean=statistics.mean(ssims), ssim_seed_sample_sd=statistics.stdev(ssims))
        seed_summary['paired_mean_gap_db'] = statistics.mean(r['edsr_minus_imdn_db'] for r in paired)
        write_csv(args.output / 'paired_seeds.csv', paired)
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 3, figsize=(14, 4), layout='constrained')
        for variant, label, color in [('base', 'EDSR (1.370M)', '#1d6aab'), ('imdn', 'IMDN (0.694M)', '#c65b20')]:
            for seed in (42, 7, 2026):
                data = curves[(variant, seed)]
                val = [r for r in data['val'] if int(r['step']) > 0]
                axes[0].plot([int(r['step']) for r in val], [float(r['psnr_rgb_db']) for r in val],
                             color=color, alpha=0.3, linewidth=1)
                axes[1].plot([int(r['step']) for r in data['train']], [float(r['l1']) for r in data['train']],
                             color=color, alpha=0.3, linewidth=1)
            steps = sorted(set(int(r['step']) for r in curves[(variant, 42)]['val']) - {0})
            lookup = [{int(r['step']): float(r['psnr_rgb_db']) for r in curves[(variant, seed)]['val']} for seed in (42, 7, 2026)]
            means = [statistics.mean(r[s] for r in lookup) for s in steps]
            deviations = [statistics.stdev(r[s] for r in lookup) for s in steps]
            axes[0].plot(steps, means, color=color, label=label)
            axes[0].fill_between(steps, [a-b for a,b in zip(means,deviations)],
                                 [a+b for a,b in zip(means,deviations)], color=color, alpha=0.13)
            axes[2].plot([str(s) for s in (42, 7, 2026)], [seed_values[(variant, s)]['test_psnr'] for s in (42, 7, 2026)],
                         marker='o', linestyle='none', color=color, label=label)
        for i, seed in enumerate((42, 7, 2026)):
            axes[2].plot([i, i], [seed_values[('base', seed)]['test_psnr'], seed_values[('imdn', seed)]['test_psnr']],
                         color='#aaaaaa', linewidth=1, zorder=0)
        for ax in axes[:2]:
            ax.set_xticks([0, 5000, 10000, 15000, 20000], ['0', '5k', '10k', '15k', '20k'])
        axes[0].set(title='Validation: mean +/- seed SD (n=3)', xlabel='Optimizer steps', ylabel='RGB PSNR (dB)')
        axes[1].set(title='Training reconstruction loss (all seeds)', xlabel='Optimizer steps', ylabel='L1 loss', yscale='log')
        axes[2].set(title='Test: paired training seeds', xlabel='Training seed', ylabel='RGB PSNR (dB)')
        for ax in axes:
            ax.grid(alpha=0.2)
        axes[0].legend()
        fig.suptitle('Fixed RealSR split | 20k steps | LR64, batch8, Adam1e-4 cosine, L1 | FP32')
        fig.savefig(args.output / 'paired_seed_review.png', dpi=160)
        fig.savefig(args.output / 'paired_seed_review.pdf')
        plt.close(fig)
    plot_controls(args.output, rows, histories)
    report = dict(status='complete' if complete else 'in_progress',
        updated_hong_kong=datetime.now(ZoneInfo('Asia/Hong_Kong')).isoformat(),
        completed=sum(r['status'] == 'complete' for r in rows), declared=len(rows),
        manifest_sha256=plan['manifest_sha256'], training_source_sha256=SOURCE,
        paired_seed_review=seed_summary, paired_seeds=paired, rows=rows, artifacts=artifacts,
        protocol=common_protocol,
        limitations=[
            'Seed SD is not a confidence interval; three paired seeds do not establish universal architecture ordering.',
            '60k probes change both update budget and cosine decay horizon, beginning from the identical seed42 initialization.',
            'Seven-block EDSR approximately matches IMDN parameter count but also changes depth.',
            'Different recipes are predeclared and validation-selected; test results are reporting endpoints.',
        ])
    (args.output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    shutil.copyfile(REVIEW / 'plan.json', args.output / 'plan.json')
    print(json.dumps(dict(status=report['status'], completed=report['completed'], declared=len(rows), seed_summary=seed_summary)))


if __name__ == '__main__':
    main()
