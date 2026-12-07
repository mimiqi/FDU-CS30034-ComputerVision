"""Audit every sampled result and publish seed statistics, curves and image panels."""
import argparse
import csv
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import time
import traceback

ROOT = Path('/inspurfs/group/mayuexin/chenlx/CGproj')
PJ = ROOT / 'FDU-CS30034-ComputerVision/pj'
EXP = ROOT / 'outputs/xiangfeng/realsr_v3_x2_families_20261202'
ORIGINAL = ROOT / 'outputs/xiangfeng/realsr_v3_x2_20261202'
CPU = ROOT / 'outputs/zhongym2024/realsr_v3_x2_20261202'
OUTPUT = PJ / 'evaluation/reported/realsr_v3_x2_families_20261202/results'
METRICS = ('psnr_rgb_db', 'ssim_rgb', 'lpips_alex', 'forward_ms')


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    temporary.replace(path)


def table(path, data):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)


def source_sha(root):
    digest = hashlib.sha256()
    for name in ('families', 'sr'):
        for path in sorted((root / name).rglob('*.py')):
            digest.update(path.relative_to(root).as_posix().encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


def audit(family, plan):
    manifest = read(Path(plan['manifest']))
    assert sha(Path(plan['manifest'])) == plan['manifest_sha256']
    ids = {s: {r['id'] for r in manifest['samples'] if r['split'] == s} for s in ('val', 'test')}
    run = EXP / 'runs' / family
    config = read(run / 'config.json')
    assert config == read(EXP / 'configs' / (family + '.json'))
    assert config['training']['max_steps'] == 20000
    assert int(rows(run / 'train.csv')[-1]['step']) == 20000
    validation = rows(run / 'validation.csv')
    best = max(validation, key=lambda r: float(r['psnr_rgb_db']))
    source = plan['model_sources'][family]
    assert source_sha(EXP / source['directory']) == source['sha256']
    probe = read(EXP / 'probes' / (family + '.json'))
    assert probe['status'] == 'passed' and probe['family_source_sha256'] == source['sha256']
    assert probe['config_sha256'] == sha(EXP / 'configs' / (family + '.json'))
    initialization = read(run / 'initialization.json')
    weights = [initialization] if family == 'mambairv2' else [initialization['denoiser'], initialization['autoencoder']]
    for weight in weights:
        assert sha(Path(weight['path'])) == weight['sha256']
    measured, common_protocol = {}, None
    checkpoint_hashes = {label: sha(run / 'checkpoints' / checkpoint)
                         for label, checkpoint in [('finetuned', 'best.pt'), ('initial', 'initial.pt')]}
    for split in ('val', 'test'):
        for label in ('finetuned', 'initial'):
            for seed in config['sampling']['final_seeds']:
                folder = EXP / 'evaluations' / split / (family + '_' + label) / ('seed' + str(seed))
                summary = read(folder / 'summary.json')
                assert summary['status'] == 'measured' and summary['sampling_seed'] == seed
                assert summary['manifest_sha256'] == plan['manifest_sha256']
                assert summary['family_source_sha256'] == source['sha256']
                assert summary['config'] == config and summary['initialization'] == initialization
                assert summary['checkpoint_sha256'] == checkpoint_hashes[label]
                assert summary['checkpoint_step'] == (int(best['step']) if label == 'finetuned' else 0)
                assert summary['inference']['mode'] == 'full-image' and not summary['inference']['self_ensemble']
                if common_protocol is None:
                    common_protocol = summary['protocol']
                assert summary['protocol'] == common_protocol
                scores = rows(folder / 'per_image.csv')
                assert len(scores) == summary['image_count'] == len(ids[split])
                assert {r['id'] for r in scores} == ids[split]
                for r in scores:
                    assert int(r['sampling_seed']) == seed
                    expected = int.from_bytes(hashlib.sha256((str(seed) + '\0' + r['id']).encode()).digest()[:4], 'little')
                    assert int(r['image_seed']) == expected
                for metric in METRICS:
                    values = [float(r[metric]) for r in scores]
                    assert all(math.isfinite(v) for v in values)
                    assert abs(statistics.mean(values) - summary[metric]) < 1e-10
                if split == 'val' and seed == 0:
                    selected = best if label == 'finetuned' else validation[0]
                    assert abs(summary['psnr_rgb_db'] - float(selected['psnr_rgb_db'])) < 2e-5
                if label == 'finetuned' and seed == 0:
                    assert all((folder / 'images' / (identity + '.png')).is_file() for identity in ids[split])
                measured[(split, label, seed)] = (summary, scores)
    return measured


def publish(family, measured):
    output = OUTPUT / family
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    shutil.copytree(EXP / 'evaluations/val' / (family + '_finetuned'), output / 'raw/val_finetuned')
    for split in ('val', 'test'):
        for label in ('finetuned', 'initial'):
            target = output / 'raw' / (split + '_' + label)
            if not target.exists():
                shutil.copytree(EXP / 'evaluations' / split / (family + '_' + label), target)
    for filename in ('train.csv', 'validation.csv', 'config.json', 'environment.json', 'initialization.json'):
        shutil.copyfile(EXP / 'runs' / family / filename, output / filename)
    shutil.copyfile(EXP / 'probes' / (family + '.json'), output / 'native_probe.json')
    shutil.copyfile(EXP / 'status' / (family + '_execution.json'), output / 'execution.json')
    summaries, paired = [], []
    for split in ('val', 'test'):
        for label in ('finetuned', 'initial'):
            repeated = [measured[(split, label, seed)] for seed in (0, 1, 2)]
            summary = repeated[0][0]
            record = dict(family=family, split=split, checkpoint=label,
                adaptation_steps=20000 if label == 'finetuned' else 0,
                selected_step=summary['checkpoint_step'], parameters=summary['parameters'],
                total_parameters=summary['total_parameters'], sampling_seeds='0,1,2',
                lr_patch=summary['config']['training']['patch_size'])
            for metric in METRICS:
                values = [s[0][metric] for s in repeated]
                record[metric + '_mean'] = statistics.mean(values)
                record[metric + '_sample_sd'] = statistics.stdev(values)
            summaries.append(record)
            maps = [{r['id']: r for r in scores} for _, scores in repeated]
            for identity in sorted(maps[0]):
                row = dict(family=family, split=split, checkpoint=label, id=identity,
                    camera=maps[0][identity]['camera'])
                for metric in METRICS:
                    values = [float(m[identity][metric]) for m in maps]
                    row[metric + '_mean'] = statistics.mean(values)
                    row[metric + '_sample_sd'] = statistics.stdev(values)
                paired.append(row)
    table(output / 'seed_statistics.csv', summaries)
    table(output / 'per_image_seed_statistics.csv', paired)
    write(output / 'audit.json', dict(status='complete', family=family,
        created_utc=datetime.now(timezone.utc).isoformat(),
        evaluation_fingerprints={str(path.relative_to(EXP)): sha(path)
            for path in (EXP / 'evaluations').glob('*/' + family + '_*/seed*/*.json')},
        interpretation='Mean and sample SD of scores across three fixed sampling seeds, never pixel averaging or best-of-seed. Seeds are sampling variability, not independent training runs.',
        initialization=measured[('test', 'finetuned', 0)][0]['initialization']))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    train, validation = rows(output / 'train.csv'), rows(output / 'validation.csv')
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for metric in ('loss', 'latent_mse', 'lpips_vgg', 'l1'):
        if metric in train[0]:
            axes[0].plot([int(r['step']) for r in train], [float(r[metric]) for r in train], label=metric)
    axes[0].set_ylabel('Native training objective (not comparable across families)')
    axes[0].legend()
    axes[1].plot([int(r['step']) for r in validation], [float(r['psnr_rgb_db']) for r in validation], 'o-')
    axes[1].set_ylabel('Validation RGB PSNR, sampling seed0')
    for ax in axes:
        ax.set_xlabel('Optimizer step')
        ax.grid(alpha=.25)
    fig.savefig(output / 'training_curves.png', dpi=180)
    fig.savefig(output / 'training_curves.pdf')
    plt.close(fig)
    return summaries


def panels(families, plan):
    # Canonical seed0 has its own tables/figures; main quantitative report uses all seeds.
    target = OUTPUT / ('panels_' + '_'.join(families))
    for split in ('val', 'test'):
        folders = [CPU / 'evaluations' / ('bicubic_val' if split == 'val' else 'bicubic')]
        folders += [ORIGINAL / 'evaluations' / split / name for name in ('imdn_finetuned', 'swinir_light_finetuned')]
        for family in families:
            raw = EXP / 'evaluations' / split / (family + '_finetuned') / 'seed0'
            normalized = target / 'canonical_inputs' / split / family
            normalized.mkdir(parents=True)
            summary = read(raw / 'summary.json')
            summary.update(method=family + '_finetuned', training_policy=summary['config']['training'], seed=42)
            # Generic figure renderer recognizes a pretrained path; raw metadata
            # retains the complete partial-transfer disclosure for ResShift.
            if family == 'resshift':
                summary['initialization'] = dict(summary['initialization'], path=summary['initialization']['denoiser']['path'])
            write(normalized / 'summary.json', summary)
            shutil.copyfile(raw / 'per_image.csv', normalized / 'per_image.csv')
            (normalized / 'images').symlink_to(raw / 'images', target_is_directory=True)
            folders.append(normalized)
        subprocess.run([sys.executable, '-B', str(EXP / 'reporting_runtime/evaluation/report_backbones.py'),
            '--evaluations', *map(str, folders), '--manifest', plan['manifest'],
            '--data-root', '/storage/group/4dvlab/chenlx/CGproj/data/RealSR_V3_x2',
            '--output', str(target / split), '--display-methods', 'bicubic', 'imdn_finetuned',
            'swinir_light_finetuned', *[f + '_finetuned' for f in families]],
            cwd=EXP / 'reporting_runtime', check=True)


def main():
    global EXP, OUTPUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--watch', action='store_true')
    parser.add_argument('--experiment', type=Path, default=EXP)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    EXP, OUTPUT = args.experiment.resolve(), args.output.resolve()
    os.umask(0o007)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    status = EXP / 'status/report_publisher.json'
    with (EXP / 'status/report_publisher.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            plan = read(EXP / 'plan.json')
            runtime = EXP / 'reporting_runtime'
            fingerprints = read(runtime / 'fingerprints.json')
            assert all(sha(runtime / name) == digest for name, digest in fingerprints.items())
            deadline = time.monotonic() + 72 * 3600
            published = set()
            all_statistics = []
            while True:
                states = {f: read(EXP / 'status' / (f + '.json')) if (EXP / 'status' / (f + '.json')).exists()
                          else {'status': 'not_started'} for f in plan['tasks']}
                for family, state in states.items():
                    if state['status'] == 'complete' and family not in published:
                        measured = audit(family, plan)
                        all_statistics.extend(publish(family, measured))
                        panels([family], plan)
                        published.add(family)
                write(status, dict(status='complete' if len(published) == len(states) else 'waiting',
                    published=sorted(published), workers=states, updated_utc=datetime.now(timezone.utc).isoformat()))
                if len(published) == len(states):
                    panels(sorted(published), plan)
                    table(OUTPUT / 'seed_statistics.csv', all_statistics)
                    write(OUTPUT / 'audit.json', dict(status='complete', plan=plan,
                        sampling='All three prespecified seeds retained; seed0 figures are separate from score means.',
                        recipe_note=plan['recipe_note']))
                    write(status, dict(status='complete', published=sorted(published), output=str(OUTPUT)))
                    return
                if not args.watch:
                    return
                if time.monotonic() > deadline:
                    raise TimeoutError('Family report watcher exceeded72h')
                time.sleep(30)
        except Exception:
            write(status, dict(status='failed', traceback=traceback.format_exc()))
            raise


if __name__ == '__main__':
    main()
