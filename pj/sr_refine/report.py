"""Publish every predeclared cell, paired deltas, curves and inspectable metadata."""
import csv
import fcntl
import json
import os
from pathlib import Path
import shutil
import statistics

from sr.utils import file_hash
from .common import check_identity, record


def rows(path):
    with Path(path).open() as handle:
        return list(csv.DictReader(handle))


def csv_file(path, data):
    with Path(path).open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)


def copy_content(source, destination):
    """Publish bytes atomically without setting another account's timestamps."""
    destination = Path(destination)
    temporary = destination.with_name(destination.name + f'.publish-{os.getpid()}.tmp')
    try:
        shutil.copyfile(source, temporary)
        temporary.chmod(0o660)
        temporary.replace(destination)
    finally:
        if temporary.exists():
            temporary.unlink()


def publish(experiment):
    experiment = Path(experiment)
    plan = check_identity(experiment)
    with (experiment / 'reports/publisher.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        unfinished = [t['name'] for t in plan['tasks'] if not (experiment / 'status' / (t['name'] + '.json')).exists()
            or json.loads((experiment / 'status' / (t['name'] + '.json')).read_text()).get('status') != 'complete']
        if unfinished:
            record(experiment / 'reports/publisher.json', dict(status='waiting', unfinished=unfinished))
            return
        comparison, paired = [], []
        for split in ('val', 'test'):
            for task in plan['tasks']:
                name = task['name']
                base = experiment / 'evaluations' / split / name
                summary = json.loads((base / 'summary.json').read_text())
                image_rows = rows(base / 'per_image.csv')
                if len(image_rows) != (41 if split == 'val' else 100):
                    raise ValueError('Unexpected evaluation count')
                validation = rows(experiment / 'runs' / name / 'validation.csv')
                best = max(validation, key=lambda row: float(row['psnr_rgb_db']))
                if int(best['step']) != summary['checkpoint_step']:
                    raise ValueError('Checkpoint was not selected by validation')
                for metric in ('psnr_rgb_db', 'ssim_rgb'):
                    if abs(statistics.mean(float(r[metric]) for r in image_rows) - summary[metric]) > 1e-10:
                        raise ValueError('Per-image metrics disagree with summary')
                comparison.append(dict(name=name, family=task['family'], condition=task['condition'],
                    seed=task['seed'], split=split, parameters=summary['parameters'],
                    selected_step=summary['checkpoint_step'], psnr_rgb_db=summary['psnr_rgb_db'],
                    ssim_rgb=summary['ssim_rgb']))
                reference = (f'edsr_base_seed{task["seed"]}' if task['family'] == 'edsr'
                             else f'imdn_imdn_global_seed{task["seed"]}')
                reference = task.get('reference_name', reference)
                reference_experiment = Path(task.get('reference_experiment', experiment))
                reference_csv = reference_experiment / 'evaluations' / split / reference / 'per_image.csv'
                if task.get('reference_per_image_sha256') and file_hash(reference_csv) != task['reference_per_image_sha256'][split]:
                    raise ValueError('Declared external reference metrics changed')
                ref = {r['id']: r for r in rows(reference_csv)}
                for image in image_rows:
                    other = ref[image['id']]
                    paired.append(dict(name=name, reference=reference, seed=task['seed'], split=split,
                        id=image['id'], camera=image['camera'],
                        delta_psnr=float(image['psnr_rgb_db']) - float(other['psnr_rgb_db']),
                        delta_ssim=float(image['ssim_rgb']) - float(other['ssim_rgb'])))
        csv_file(experiment / 'reports/comparison.csv', comparison)
        csv_file(experiment / 'reports/paired_deltas.csv', paired)
        aggregates = []
        for condition in sorted({t['condition'] for t in plan['tasks']}):
            for split in ('val', 'test'):
                group = [r for r in comparison if r['condition'] == condition and r['split'] == split]
                aggregates.append(dict(condition=condition, split=split, n_crop_seeds=len(group),
                    psnr_mean=statistics.mean(r['psnr_rgb_db'] for r in group),
                    psnr_sample_sd=statistics.stdev(r['psnr_rgb_db'] for r in group),
                    ssim_mean=statistics.mean(r['ssim_rgb'] for r in group),
                    ssim_sample_sd=statistics.stdev(r['ssim_rgb'] for r in group)))
        csv_file(experiment / 'reports/seed_statistics.csv', aggregates)
        controls = [json.loads(path.read_text()) for path in sorted((experiment / 'evaluations').glob('*/*/summary.json'))
                    if json.loads(path.read_text())['method'] not in {t['name'] for t in plan['tasks']}]
        initialization_note = plan.get('initialization_note') or ('EDSR uses3 independent random backbone/module/crop seeds; IMDN uses3 crop seeds with fixed original official weights.'
            if plan.get('experiment_type') == 'scratch_joint_and_official_reset' else
            'Paired continuation crop seeds with fixed parent and module initialization; no claim about architecture ceilings or field-first novelty.')
        record(experiment / 'reports/analysis.json', dict(status='measured', source_sha256=plan['source_sha256'],
            manifest_sha256=plan['manifest_sha256'], comparison=comparison, aggregates=aggregates,
            inference_controls=controls, interpretation=[
                initialization_note,
                'Inspect validation and camera/region consistency; all predeclared conditions retained, including step0 selections.',
                'EDSR and IMDN have different parent training histories; within-family deltas support the architecture adjustment analysis.',
                'RGB metrics use unquantized predictions. PNGs are display artifacts.',
            ]))
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        families = sorted({task['family'] for task in plan['tasks']})
        figure, axes = plt.subplots(2, len(families), figsize=(6.5 * len(families), 8), constrained_layout=True, squeeze=False)
        for task in plan['tasks']:
            column = families.index(task['family'])
            train_rows = rows(experiment / 'runs' / task['name'] / 'train.csv')
            val_rows = rows(experiment / 'runs' / task['name'] / 'validation.csv')
            axes[0, column].plot([int(r['step']) for r in train_rows], [float(r['l1']) for r in train_rows], label=task['name'])
            axes[1, column].plot([int(r['step']) for r in val_rows], [float(r['psnr_rgb_db']) for r in val_rows], label=task['name'])
        for col, family in enumerate(families):
            title = family.upper()
            axes[0, col].set_title(title + ': training L1')
            axes[1, col].set_title(title + ': validation RGB PSNR')
            for axis in axes[:, col]:
                axis.set_xlabel('Updates')
                axis.grid(alpha=.2)
            axes[0, col].legend(fontsize=6)
        figure.savefig(experiment / 'reports/training_curves.png', dpi=160)
        plt.close(figure)
        root = Path('/inspurfs/group/mayuexin/chenlx/CGproj')
        destination = root / 'FDU-CS30034-ComputerVision/pj/evaluation/reported' / experiment.name
        if not destination.exists():
            destination.mkdir(mode=0o2770)
        selection_name = 'local_selection.json' if plan.get('experiment_type') == 'scratch_joint_and_official_reset' else 'inference_window_selection.json'
        names = ['comparison.csv', 'paired_deltas.csv', 'seed_statistics.csv', 'analysis.json', 'training_curves.png']
        if plan['controls'] or (experiment / 'reports' / selection_name).exists():
            names.append(selection_name)
        for name in names:
            copy_content(experiment / 'reports' / name, destination / name)
        copy_content(experiment / 'plan.json', destination / 'plan.json')
        record(destination / 'artifacts.json', dict(experiment=str(experiment),
            source=str(experiment / 'source'), runs=str(experiment / 'runs'),
            evaluations=str(experiment / 'evaluations'),
            note='Checkpoints, full per-image metrics, PNG cases and logs remain at the recorded absolute paths.'))
        record(experiment / 'reports/publisher.json', dict(status='complete', published=str(destination)))
