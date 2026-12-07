"""Validation-only screening followed by independent scratch/official-start runs."""
import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time
import traceback

from sr.utils import file_hash, write_json
from .common import check_identity, code_hash, record
from .hpc import LEASES, child_environment, preflight


def resolve_selection(experiment):
    experiment = Path(experiment)
    plan = check_identity(experiment)
    selection_path = experiment / 'reports/local_selection.json'
    with (experiment / 'status/local_selection.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if selection_path.exists():
            selection = json.loads(selection_path.read_text())
            for name, fingerprint in selection['resolved_configs_sha256'].items():
                if file_hash(experiment / 'configs' / (name + '.json')) != fingerprint:
                    raise ValueError('Resolved training config changed')
            return selection
        grid = []
        expected_ids = {s['id'] for s in json.loads(Path(plan['manifest']).read_text())['samples'] if s['split'] == 'val'}
        for control in plan['controls']:
            folder = experiment / 'evaluations/val' / control['name']
            if not (folder / 'summary.json').exists():
                return None
            summary = json.loads((folder / 'summary.json').read_text())
            with (folder / 'per_image.csv').open() as handle:
                rows = list(csv.DictReader(handle))
            if (summary['split'] != 'val' or summary['source_sha256'] != plan['source_sha256'] or
                    summary['checkpoint_sha256'] != plan['parents'][control['family']]['sha256'] or
                    {row['id'] for row in rows} != expected_ids or len(rows) != 41):
                raise ValueError('Invalid validation screening provenance')
            if abs(sum(float(r['psnr_rgb_db']) for r in rows) / len(rows) - summary['psnr_rgb_db']) > 1e-10:
                raise ValueError('Screening per-image mean mismatch')
            grid.append(dict(**control, psnr_rgb_db=summary['psnr_rgb_db'], ssim_rgb=summary['ssim_rgb'],
                             summary_sha256=file_hash(folder / 'summary.json')))
        selected = max((c for c in grid if c.get('window')),
                       key=lambda c: (c['psnr_rgb_db'], -c['window'], -len(c['blocks'])))
        configs = {}
        for task in plan['tasks']:
            if not task.get('resolve_local_from_validation'):
                continue
            template = experiment / 'config_templates' / (task['name'] + '.json')
            if file_hash(template) != task['config_template_sha256']:
                raise ValueError('Original training template changed')
            config = json.loads(template.read_text())
            config['model'].update(cca_scope='local', cca_window=selected['window'], cca_blocks=selected['blocks'])
            write_json(experiment / 'configs' / (task['name'] + '.json'), config)
            configs[task['name']] = file_hash(experiment / 'configs' / (task['name'] + '.json'))
        record(selection_path, dict(status='selected', selected=selected, candidates=grid,
            resolved_configs_sha256=configs, test_used_for_selection=False,
            rule='Best local validation PSNR, ties prefer smaller window then fewer blocks; global reported separately.',
            training_reset='Every IMDN run loads original official weights, never screening-model output.'))
        return json.loads(selection_path.read_text())


def worker(experiment, lane_name):
    os.umask(0o007)
    experiment = Path(experiment)
    plan = check_identity(experiment)
    lane = plan['lanes'][lane_name]
    identity = dict(lane=lane, pid=os.getpid(), source_sha256=code_hash())
    status = experiment / 'status' / ('lane_' + lane_name + '.json')
    smoke = json.loads((experiment / 'probes/joint_gpu_smoke.json').read_text())
    if smoke['status'] != 'passed' or smoke['source_sha256'] != plan['source_sha256']:
        raise ValueError('Current source has not passed CUDA smoke validation')
    with (experiment / 'status' / ('lane_' + lane_name + '.lock')).open('a') as local_lock, (
            LEASES / ('gpu_' + lane['gpu'] + '.lock')).open('a') as gpu_lock:
        fcntl.flock(local_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(gpu_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            record(experiment / 'probes' / (lane_name + '_preflight.json'), preflight(lane))

            def execute(module, arguments, label):
                preflight(lane)
                with (experiment / 'logs' / (label + '.log')).open('a') as log:
                    subprocess.run([plan['python'], '-B', '-u', '-m', module,
                        '--experiment', str(experiment), *arguments], cwd=experiment / 'source',
                        env=child_environment(lane), stdout=log, stderr=subprocess.STDOUT, check=True)

            for name in lane['controls']:
                record(status, dict(status='validation_screening', name=name, **identity))
                execute('sr_refine.evaluate', ['--name', name, '--split', 'val'], name + '_val')
            if lane_name.startswith('imdn_'):
                started = time.monotonic()
                while resolve_selection(experiment) is None:
                    record(status, dict(status='waiting_for_other_screening_lane', **identity))
                    for other in ('imdn_global', 'imdn_local'):
                        path = experiment / 'status' / ('lane_' + other + '.json')
                        if path.exists() and json.loads(path.read_text()).get('status') == 'failed':
                            raise RuntimeError('Other screening lane failed; preserve evidence and stop dependent training')
                    if time.monotonic() - started > 1800:
                        raise TimeoutError('Validation screening barrier exceeded30 minutes')
                    time.sleep(5)
            for name in lane['tasks']:
                task = next(t for t in plan['tasks'] if t['name'] == name)
                task_status = experiment / 'status' / (name + '.json')
                if task_status.exists() and json.loads(task_status.read_text()).get('status') == 'complete':
                    continue
                config_hash = file_hash(experiment / 'configs' / (name + '.json'))
                if task.get('resolve_local_from_validation'):
                    expected_hash = resolve_selection(experiment)['resolved_configs_sha256'][name]
                else:
                    expected_hash = task['config_template_sha256']
                if config_hash != expected_hash:
                    raise ValueError('Training configuration differs from predeclared/resolved settings')
                record(status, dict(status='training', task=name, **identity))
                execute('sr_refine.train', ['--task', name], name + '_train')
                record(task_status, dict(status='evaluating', name=name, **identity))
                for split in ('val', 'test'):
                    execute('sr_refine.evaluate', ['--name', name, '--split', split], name + '_' + split)
                record(task_status, dict(status='complete', name=name, **identity))
                print(name, 'complete', flush=True)
            record(status, dict(status='complete', **identity))
        except BaseException:
            record(status, dict(status='failed', **identity, traceback=traceback.format_exc()))
            raise
    # Publication is CPU-only and has its own status; never relabel completed
    # training as failed because a final report copy could not finish.
    from .joint_report import publish
    try:
        publish(experiment)
    except BaseException:
        record(experiment / 'reports/publisher.json', dict(status='failed', traceback=traceback.format_exc()))
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', type=Path, required=True)
    parser.add_argument('--lane', required=True)
    args = parser.parse_args()
    worker(args.experiment, args.lane)
