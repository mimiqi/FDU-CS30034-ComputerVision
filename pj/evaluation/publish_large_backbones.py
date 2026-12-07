"""Audit completed large-model runs and publish paired scores and figures."""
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

PJ = Path(__file__).resolve().parents[1]
ROOT = PJ.parent.parent
EXP = ROOT / 'outputs/xiangfeng/realsr_v3_x2_large_20261202'
ORIGINAL = ROOT / 'outputs/xiangfeng/realsr_v3_x2_20261202'
CPU = ROOT / 'outputs/zhongym2024/realsr_v3_x2_20261202'
OUTPUT = PJ / 'evaluation/reported/realsr_v3_x2_large_20261202'
STATUS = EXP / 'status/report_publisher.json'
VARIANTS = ('hat_l', 'atd_v2')


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def source_sha(directory):
    digest = hashlib.sha256()
    for path in sorted(directory.rglob('*.py')):
        digest.update(path.relative_to(directory).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def freeze_runtime():
    runtime = EXP / 'reporting_runtime'
    if not runtime.exists():
        runtime.mkdir()
        shutil.copytree(PJ / 'sr', runtime / 'sr', ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
        (runtime / 'evaluation').mkdir()
        shutil.copyfile(PJ / 'evaluation/report_backbones.py', runtime / 'evaluation/report_backbones.py')
        write(runtime / 'fingerprints.json', dict(source_sha256=source_sha(runtime / 'sr'),
              reporter_sha256=sha(runtime / 'evaluation/report_backbones.py')))
    frozen = read(runtime / 'fingerprints.json')
    assert source_sha(runtime / 'sr') == frozen['source_sha256']
    assert sha(runtime / 'evaluation/report_backbones.py') == frozen['reporter_sha256']
    return runtime


def audit(plan):
    manifest_path = Path(plan['manifest'])
    assert sha(manifest_path) == plan['manifest_sha256']
    manifest = read(manifest_path)
    ids = {split: {r['id'] for r in manifest['samples'] if r['split'] == split} for split in ('val', 'test')}
    common_protocol, measured = None, {}
    for variant in VARIANTS:
        run = EXP / 'runs' / variant
        config = read(run / 'config.json')
        assert config == read(EXP / 'configs' / (variant + '.json'))
        assert config['training']['max_steps'] == 20000 and config['training']['seed'] == 42
        assert int(rows(run / 'train.csv')[-1]['step']) == 20000
        validation = rows(run / 'validation.csv')
        best = max(validation, key=lambda row: float(row['psnr_rgb_db']))
        source = plan['model_sources'][variant]
        assert source_sha(EXP / source['directory'] / 'sr') == source['sha256']
        environment = read(run / 'environment.json')
        assert environment['source_sha256'] == source['sha256']
        assert environment['precision'] == dict(dtype='float32', autocast=False,
            cudnn_allow_tf32=False, matmul_allow_tf32=False, deterministic=True)
        probe = read(EXP / 'probes' / (variant + '.json'))
        assert probe['status'] == 'passed' and probe['source_sha256'] == source['sha256']
        weight = ROOT / 'outputs/zhongym2024/pretrained' / plan['tasks'][variant]['checkpoint']
        weight_metadata = read(weight.with_suffix(weight.suffix + '.json'))
        assert sha(weight) == weight_metadata['sha256']
        measured[variant] = {}
        for split in ('val', 'test'):
            for suffix, checkpoint, step in [('finetuned', 'best.pt', int(best['step'])), ('pretrained', 'initial.pt', 0)]:
                name = variant + '_' + suffix
                folder = EXP / 'evaluations' / split / name
                summary = read(folder / 'summary.json')
                assert summary['status'] == 'measured' and summary['method'] == name
                assert summary['manifest_sha256'] == plan['manifest_sha256']
                assert summary['training_source_sha256'] == source['sha256']
                assert summary['checkpoint_step'] == step and summary['seed'] == 42
                assert summary['checkpoint_sha256'] == sha(run / 'checkpoints' / checkpoint)
                assert summary['training_policy'] == {k: v for k, v in config['training'].items() if k != 'seed'}
                assert summary['initialization']['sha256'] == weight_metadata['sha256']
                assert summary['initialization']['strict'] is True
                assert summary['inference']['mode'] == 'full-image' and not summary['inference']['self_ensemble']
                if common_protocol is None:
                    common_protocol = summary['protocol']
                assert summary['protocol'] == common_protocol
                scores = rows(folder / 'per_image.csv')
                assert len(scores) == summary['image_count'] == len(ids[split])
                assert {s['id'] for s in scores} == ids[split]
                for metric in ('psnr_rgb_db', 'ssim_rgb'):
                    values = [float(s[metric]) for s in scores]
                    assert all(math.isfinite(v) for v in values)
                    assert abs(statistics.mean(values) - summary[metric]) < 1e-10
                if split == 'val' and suffix == 'finetuned':
                    assert abs(summary['psnr_rgb_db'] - float(best['psnr_rgb_db'])) < 1e-10
                if suffix == 'finetuned':
                    assert all((folder / 'images' / (identity + '.png')).is_file() for identity in ids[split])
                measured[variant][split + '_' + suffix] = summary
    return measured


def publish(plan, runtime, requested_output):
    measured = audit(plan)
    output = requested_output
    attempt = 0
    # Preserve partial reports if a previous attempt failed; never overwrite a report.
    while output.exists():
        attempt += 1
        output = requested_output.with_name(requested_output.name + '_retry' + str(attempt))
    output.mkdir(parents=True)
    original_names = ['edsr_retrained', 'imdn_scratch', 'imdn_finetuned',
                      'swinir_light_finetuned', 'imdn_pretrained', 'swinir_light_pretrained']
    for split in ('val', 'test'):
        folders = [CPU / 'evaluations' / ('bicubic_val' if split == 'val' else 'bicubic')]
        folders += [ORIGINAL / 'evaluations' / split / name for name in original_names]
        folders += [EXP / 'evaluations' / split / (variant + '_' + suffix)
                    for variant in VARIANTS for suffix in ('finetuned', 'pretrained')]
        subprocess.run([sys.executable, '-B', str(runtime / 'evaluation/report_backbones.py'),
            '--evaluations', *map(str, folders), '--manifest', plan['manifest'],
            '--data-root', '/storage/group/4dvlab/chenlx/CGproj/data/RealSR_V3_x2',
            '--runs', *map(str, [ORIGINAL / 'runs' / name for name in ('base', 'imdn_scratch', 'imdn', 'swinir_light')]),
            *map(str, [EXP / 'runs' / variant for variant in VARIANTS]),
            '--display-methods', 'bicubic', 'imdn_finetuned', 'swinir_light_finetuned',
            'hat_l_finetuned', 'atd_v2_finetuned', '--output', str(output / split)], check=True)
    for variant in VARIANTS:
        destination = output / 'records' / variant
        destination.mkdir(parents=True)
        for name in ('config.json', 'environment.json', 'train.csv', 'validation.csv'):
            shutil.copyfile(EXP / 'runs' / variant / name, destination / name)
        execution = EXP / 'status' / (variant + '_execution.json')
        if execution.exists():
            shutil.copyfile(execution, destination / 'execution.json')
        shutil.copyfile(EXP / 'probes' / (variant + '.json'), destination / 'gpu_probe.json')
        weight = ROOT / 'outputs/zhongym2024/pretrained' / plan['tasks'][variant]['checkpoint']
        shutil.copyfile(weight.with_suffix(weight.suffix + '.json'), destination / 'official_weight.json')
        for split in ('val', 'test'):
            for suffix in ('finetuned', 'pretrained'):
                source = EXP / 'evaluations' / split / (variant + '_' + suffix)
                target = destination / split / suffix
                target.mkdir(parents=True)
                for name in ('summary.json', 'per_image.csv'):
                    shutil.copyfile(source / name, target / name)
    for name in ('official_weights_cpu.json', 'hat_l_memory_adapter_cpu.json'):
        shutil.copyfile(EXP / 'probes' / name, output / name)
    write(output / 'plan.json', plan)
    write(output / 'report.json', dict(status='complete', measured=measured,
        reporting_runtime=read(runtime / 'fingerprints.json'),
        source_snapshots=plan['model_sources'],
        limitations=['Official pretraining corpora and model sizes differ; comparisons do not isolate architecture alone.',
          'RealSR adaptation uses a common 20k-step recipe, not each paper\'s optimized training schedule.',
          'One adaptation seed per large model; the separate scratch review has three paired EDSR/IMDN seeds.',
          'Selection uses validation PSNR; test is a reporting endpoint.',
          'Whole-image features and global statistics; HAT batches independent attention windows without spatial tiling.',
          'PNG images are for display; metrics use float predictions, with no extra border crop or quantization.']))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--watch', action='store_true')
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    os.environ.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2')
    with (EXP / 'status/report_publisher.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        previous = read(STATUS) if STATUS.exists() else {}
        if previous.get('status') == 'complete':
            print(json.dumps(previous))
            return
        runtime, plan = freeze_runtime(), read(EXP / 'plan.json')
        started = time.monotonic()
        try:
            while True:
                states = {v: read(EXP / 'status' / (v + '.json')) for v in VARIANTS}
                if any(s['status'] == 'failed' for s in states.values()):
                    raise RuntimeError('A large-model worker failed; inspect the preserved worker trace')
                if all(s['status'] == 'complete' for s in states.values()):
                    result = publish(plan, runtime, args.output)
                    write(STATUS, dict(status='complete', output=str(result), updated_utc=datetime.now(timezone.utc).isoformat()))
                    print(str(result), flush=True)
                    return
                if not args.watch:
                    raise RuntimeError('Both large-model workers must finish before publication; use --watch')
                write(STATUS, dict(status='watching', pid=os.getpid(), workers={v: s['status'] for v, s in states.items()},
                    intended_output=str(args.output), updated_utc=datetime.now(timezone.utc).isoformat()))
                if time.monotonic() - started > 60 * 3600:
                    raise TimeoutError('Large-model publisher exceeded sixty hours')
                time.sleep(30)
        except Exception:
            write(STATUS, dict(status='failed', traceback=traceback.format_exc(), updated_utc=datetime.now(timezone.utc).isoformat()))
            raise


if __name__ == '__main__':
    main()
