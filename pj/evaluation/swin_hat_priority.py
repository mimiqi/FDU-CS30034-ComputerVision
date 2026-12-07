"""Reassign project lanes while retaining checkpoint, RNG and process identity.

This is an operational controller. Frozen sr/sr_lineage implementations and all
model/training configurations remain unchanged. Adopt actions replace only a
supervisor; pause actions freeze and archive a verified project process group.
"""
import argparse
import csv
from datetime import datetime
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import statistics
import subprocess
import sys
import time


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def record(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n')
    temporary.replace(path)


def rows(path):
    if not Path(path).exists():
        return []
    with Path(path).open() as handle:
        return list(csv.DictReader(handle))


def proc(pid):
    folder = Path('/proc') / str(pid)
    try:
        tail = (folder / 'stat').read_text().rsplit(')', 1)[1].split()
        return dict(pid=pid, uid=folder.stat().st_uid, state=tail[0],
            ppid=int(tail[1]), pgid=int(tail[2]), start_ticks=int(tail[19]),
            args=(folder / 'cmdline').read_bytes().decode().rstrip('\0').split('\0'),
            cgroup=(folder / 'cgroup').read_text())
    except FileNotFoundError:
        return None


def option(args, key):
    return args[args.index(key) + 1] if key in args else None


def validate_process(actual, expected, experiment, role, name, sluid):
    if (actual is None or actual['state'] == 'Z' or actual['pid'] <= 1
            or actual['pid'] == os.getpid() or actual['uid'] != os.getuid()
            or actual['start_ticks'] != expected['start_ticks']
            or actual['pid'] != expected['pid']
            or '/' + sluid + '/' not in actual['cgroup']
            or option(actual['args'], '--experiment') != str(experiment)):
        raise RuntimeError('Project process identity changed')
    args = actual['args']
    if role == 'train':
        if 'sr_lineage.train' not in args or option(args, '--task') != name:
            raise RuntimeError('Not the expected training process')
    elif role == 'worker':
        if 'worker' not in args or option(args, '--lane') != name:
            raise RuntimeError('Not the expected old supervisor')
    else:
        raise ValueError('Unknown process role')


def checked_group(group, worker, training, experiment, lane_name, task, sluid):
    if worker['pid'] != worker['pgid'] or training['pgid'] != worker['pid']:
        raise RuntimeError('Unexpected project session/process group')
    if {worker['pid'], training['pid']} - {p['pid'] for p in group}:
        raise RuntimeError('Incomplete project process group')
    for member in group:
        role, name = ('worker', lane_name) if member['pid'] == worker['pid'] else ('train', task)
        validate_process(member, member, experiment, role, name, sluid)
        if member['pgid'] != worker['pid']:
            raise RuntimeError('Unexpected process-group member')
    return worker['pid']


def freeze_archive_terminate(pgid, archive, send=os.killpg):
    """An archive failure resumes the original job without terminating it."""
    if pgid <= 1 or pgid == os.getpgrp():
        raise RuntimeError('Unsafe process-group identifier')
    send(pgid, signal.SIGSTOP)
    try:
        result = archive()
    except BaseException:
        send(pgid, signal.SIGCONT)
        raise
    send(pgid, signal.SIGTERM)
    send(pgid, signal.SIGCONT)
    return result


def same_live(expected):
    actual = proc(expected['pid'])
    return bool(actual and actual['state'] != 'Z' and actual['start_ticks'] == expected['start_ticks'])


def wait_dead(expected, seconds=60):
    deadline = time.monotonic() + seconds
    while same_live(expected):
        if time.monotonic() >= deadline:
            raise RuntimeError('Project process did not exit; no GPU launch permitted')
        time.sleep(1)


def checkpoint_identity(state, plan, task, config, step=None):
    if (state['source_sha256'] != plan['source_sha256']
            or state['manifest_sha256'] != plan['manifest_sha256']
            or state['parent'] != task['parent'] or state['config'] != config
            or (step is not None and state['step'] != step)
            or not {'model', 'optimizer', 'scheduler', 'torch_rng', 'cuda_rng', 'best_model'} <= state.keys()):
        raise RuntimeError('Checkpoint identity or resumable state changed')


class Controller:
    def __init__(self, experiment, lane_name):
        self.e = experiment.resolve()
        self.plan = read(self.e / 'plan.json')
        self.policy = self.plan['priority_revision']
        if sha(__file__) != self.policy['controller_sha256']:
            raise RuntimeError('Priority controller changed')
        self.name = lane_name
        self.lane = self.plan['lanes'][lane_name]
        original = self.e / 'controllers/swin_hat_hpc.py'
        if sha(original) != self.plan['controller_sha256']:
            raise RuntimeError('Original controller changed')
        spec = importlib.util.spec_from_file_location('original_hpc', original)
        self.hpc = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.hpc)
        sys.path.insert(0, str(self.e / 'source'))
        from sr_lineage.common import check_identity
        check_identity(self.e)
        self.handles = []
        self.state = self.e / 'status' / ('lane_' + self.name + '.json')

    def task(self, name):
        return next(t for t in self.plan['tasks'] if t['name'] == name)

    def status(self, status, name=None, **extra):
        record(self.state, dict(status=status, pid=os.getpid(), name=name,
            lane=self.lane, priority_revision=self.policy['id'], **extra))

    def lock(self):
        for path in [self.e / 'status' / ('lane_' + self.name + '.lock'),
                     self.hpc.LEASES / ('gpu_' + self.lane['gpu'] + '.lock')]:
            handle = path.open('a')
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.handles.append(handle)

    def ready(self, required_seconds=3600):
        deadline = time.monotonic() + 45
        while True:
            try:
                return self.hpc.preflight(dict(self.lane, required_seconds=required_seconds))
            except (RuntimeError, FileNotFoundError):
                if time.monotonic() >= deadline:
                    raise
                time.sleep(2)

    def inspect_old(self):
        op = self.policy['operations'][self.name]
        inspected = self.hpc.inspect(self.lane['job'])
        device = next(d for d in inspected['devices'] if d['gpu'] == self.lane['gpu'])
        active = [p for p in device['processes'] if not p['known_holder']]
        if len(active) != 1 or active[0]['pid'] != op['training']['pid']:
            raise RuntimeError('Unexpected GPU workload; no process action permitted')
        sluid = inspected['fields']['SLUID']
        worker, training = proc(op['worker']['pid']), proc(op['training']['pid'])
        validate_process(worker, op['worker'], self.e, 'worker', self.name, sluid)
        validate_process(training, op['training'], self.e, 'train', op['old_task'], sluid)
        if worker['pgid'] != worker['pid'] or training['pgid'] != worker['pid']:
            raise RuntimeError('Project process group changed')
        return op, inspected, worker, training

    def adopt(self):
        op, inspected, worker, training = self.inspect_old()
        if self.lane['tasks'][0] != op['old_task']:
            raise RuntimeError('Adopted task no longer heads its queue')
        record(self.e / 'probes' / ('priority_' + self.name + '_adoption.json'),
            dict(old_supervisor=worker, training=training, action='replace_supervisor_only',
                 new_pid=os.getpid(), training_continues=True))
        # Only the verified supervisor receives a signal. Its training child,
        # data workers and all GPU/holder processes keep running.
        os.kill(worker['pid'], signal.SIGTERM)
        wait_dead(worker)
        self.lock()
        self.status('training', op['old_task'], adopted_training=training)
        while same_live(training):
            time.sleep(10)
        complete = read(self.e / 'runs' / op['old_task'] / 'training_complete.json')
        if (complete['status'] != 'complete' or complete['step'] != 60000
                or complete['source_sha256'] != self.plan['source_sha256']):
            raise RuntimeError('Adopted training exited without completion')
        self.finish(op['old_task'])
        self.queue(self.lane['tasks'][1:])

    def archive(self, name, destination, expected_step=None):
        import shutil
        import torch
        destination.mkdir(parents=True, exist_ok=False)
        run = self.e / 'runs' / name
        source = run / 'checkpoints/last.pt'
        target = destination / 'last.pt'
        shutil.copyfile(source, target)
        state = torch.load(target, map_location='cpu', weights_only=True)
        checkpoint_identity(state, self.plan, self.task(name),
            read(self.e / 'configs' / (name + '.json')), expected_step)
        shutil.copyfile(run / 'checkpoints/best.pt', destination / 'best.pt')
        files = ['train.csv', 'validation.csv', 'module_diagnostics.csv', 'config.json',
                 'environment.json', 'resume_environment.json']
        for filename in files:
            f = run / filename
            if f.exists():
                shutil.copyfile(f, destination / filename)
        evidence = dict(name=name, step=state['step'], selected_step=state['best_step'],
            source_sha256=state['source_sha256'], manifest_sha256=state['manifest_sha256'],
            last_sha256=sha(target), best_sha256=sha(destination / 'best.pt'),
            optimizer_scheduler_and_rng_preserved=True)
        record(destination / 'identity.json', evidence)
        return evidence

    def pause_replace(self):
        op, inspected, worker, training = self.inspect_old()
        target = op['pause_step']
        log = self.e / 'logs' / (op['old_task'] + '_train.log')
        marker = op['old_task'] + ' validation ' + str(target) + ' '
        deadline = time.monotonic() + 3600
        record(self.e / 'probes' / ('priority_' + self.name + '_waiting.json'),
            dict(status='waiting_for_saved_validation', task=op['old_task'], step=target, pid=os.getpid()))
        while True:
            if not same_live(training) or not same_live(worker):
                raise RuntimeError('Expected training exited before its pause boundary')
            with log.open('rb') as handle:
                handle.seek(max(0, log.stat().st_size - 16384))
                tail = handle.read().decode(errors='replace')
            if marker in tail:
                break
            if time.monotonic() >= deadline:
                raise RuntimeError('Pause checkpoint deadline exceeded; training left running')
            time.sleep(2)
        op, inspected, worker, training = self.inspect_old()
        group_ids = [int(line.split()[0]) for line in subprocess.check_output(
            ['ps', '-eo', 'pid=,pgid='], text=True).splitlines()
            if len(line.split()) == 2 and int(line.split()[1]) == worker['pid']]
        members = [proc(pid) for pid in group_ids]
        if any(p is None for p in members):
            raise RuntimeError('Process group changed during verification')
        pgid = checked_group(members, worker, training, self.e, self.name,
                             op['old_task'], inspected['fields']['SLUID'])
        holders = {p['pid'] for d in inspected['devices'] for p in d['processes'] if p['known_holder']}
        if holders.intersection(group_ids):
            raise RuntimeError('Holder unexpectedly belongs to project process group')
        destination = self.e / 'priority_pauses' / self.policy['id'] / op['old_task']
        evidence = freeze_archive_terminate(pgid,
            lambda: self.archive(op['old_task'], destination, target))
        for member in members:
            wait_dead(member)
        record(self.e / 'status' / (op['old_task'] + '.json'),
            dict(status='paused_for_baseline', name=op['old_task'], step=target,
                 resume_lane=self.task(op['old_task'])['lane'], archive=str(destination)))
        record(self.e / 'probes' / ('priority_' + self.name + '_pause.json'),
            dict(status='paused_and_archived', stopped_group=members, preserved_holder_pids=sorted(holders),
                 checkpoint=evidence, uncheckpointed_update_note='Polling every2s after completed checkpoint; any subsequent unlogged updates are discarded.'))
        self.lock()
        self.ready(required_seconds=30 * 3600)
        self.queue(self.lane['tasks'])

    def finish(self, name):
        self.ready()
        self.status('evaluating', name)
        record(self.e / 'status' / (name + '.json'), dict(status='evaluating', name=name))
        for split in ['val', 'test']:
            self.hpc.execute(self.e, 'sr_lineage.evaluate', ['--name', name, '--split', split],
                             name + '_' + split, self.lane)
        record(self.e / 'status' / (name + '.json'), dict(status='complete', name=name))
        self.hpc.execute(self.e, 'sr_lineage.report', [], name + '_report', dict(self.lane, gpu=''))
        self.stage_report()

    def stage_report(self):
        # Pure CPU CSV analysis. No checkpoints or test scores are used here.
        output = Path(self.plan['reported']) / 'priority_20k_review'
        output.mkdir(exist_ok=True)
        with (self.e / 'reports/priority20k.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            values = []
            for task in self.plan['tasks']:
                history = rows(self.e / 'runs' / task['name'] / 'validation.csv')
                if not any(int(r['step']) == 20000 for r in history):
                    continue
                selected = max((r for r in history if int(r['step']) <= 20000),
                               key=lambda r: float(r['psnr_rgb_db']))
                values.append(dict(name=task['name'], condition=task['condition'], seed=task['seed'],
                    budget=20000, selected_step=int(selected['step']),
                    psnr_rgb_db=float(selected['psnr_rgb_db']), ssim_rgb=float(selected['ssim_rgb'])))
            paired = []
            for condition, reference in self.plan['contrasts']:
                for metric in ['psnr_rgb_db', 'ssim_rgb']:
                    delta = {}
                    for seed in [42, 7, 2026]:
                        a = next((r for r in values if r['condition'] == condition and r['seed'] == seed), None)
                        b = next((r for r in values if r['condition'] == reference and r['seed'] == seed), None)
                        if a and b:
                            delta[seed] = a[metric] - b[metric]
                    if len(delta) == 3:
                        paired.append(dict(condition=condition, reference=reference, metric=metric,
                            delta_seed42=delta[42], delta_seed7=delta[7], delta_seed2026=delta[2026],
                            delta_mean=statistics.mean(delta.values()),
                            delta_sample_sd=statistics.stdev(delta.values()),
                            positive_seeds=sum(v > 0 for v in delta.values())))
            for filename, data in [('comparison.csv', values), ('paired_effects.csv', paired)]:
                if data:
                    with (output / (filename + '.tmp')).open('w', newline='') as handle:
                        writer = csv.DictWriter(handle, fieldnames=list(data[0]))
                        writer.writeheader();writer.writerows(data)
                    (output / (filename + '.tmp')).replace(output / filename)
            record(output / 'status.json', dict(captured=datetime.now().astimezone().isoformat(),
                available_cells=len(values), declared_cells=15,
                w16_seeds=sum(r['condition'] == 'swin_w16' for r in values),
                source_sha256=self.plan['source_sha256'],
                policy='Validation PSNR selection within20k budget; SSIM at the same selected checkpoint; original60k LR schedule. No test-based setting selection.'))

    def queue(self, names):
        for name in names:
            if self.task(name)['lane'] != self.name:
                raise RuntimeError('Task ownership changed; do not launch')
            path = self.e / 'status' / (name + '.json')
            if path.exists() and read(path).get('status') == 'complete':
                continue
            self.ready()
            self.status('training', name)
            if name in self.policy['baseline_stage_tasks']:
                stage = self.e / 'stage_checkpoints/20000' / name
                if not stage.exists():
                    self.hpc.execute(self.e, 'sr_lineage.train', ['--task', name, '--stop-after', '20000'],
                                     name + '_train', self.lane)
                    self.archive(name, stage, 20000)
                    self.stage_report()
            self.hpc.execute(self.e, 'sr_lineage.train', ['--task', name], name + '_train', self.lane)
            self.finish(name)
        self.status('complete')


if __name__ == '__main__':
    os.umask(0o007)
    os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['adopt', 'pause-replace'])
    parser.add_argument('--experiment', type=Path, required=True)
    parser.add_argument('--lane', required=True)
    args = parser.parse_args()
    controller = Controller(args.experiment, args.lane)
    try:
        operation = controller.e / 'status' / ('priority_transition_' + args.lane + '.lock')
        with operation.open('a') as handle:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if args.action == 'adopt':
                controller.adopt()
            else:
                controller.pause_replace()
    except BaseException:
        import traceback
        controller.status('priority_controller_failed', traceback=traceback.format_exc())
        raise
