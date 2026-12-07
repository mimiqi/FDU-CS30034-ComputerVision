"""Frozen-source, paired-seed and recipe review on authorized xiangfeng GPUs."""
from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import pwd
import re
import shlex
import shutil
import socket
import subprocess
import sys
import traceback
from datetime import datetime, timezone

PJ = Path(__file__).resolve().parents[1]
ROOT = PJ.parent.parent
EXP = ROOT / 'outputs/xiangfeng/realsr_v3_x2_review_20261202'
PYTHON = '/inspurfs/group/mayuexin/chenlx/miniconda3/envs/metrics/bin/python'
MANIFEST = ROOT / 'outputs/xiangfeng/realsr_v3_x2_20261202/manifests/realsr_v3_x2_seed42.json'
DATA = '/storage/group/4dvlab/chenlx/CGproj/data/RealSR_V3_x2'
EXPECTED_SOURCE = '979b16519a0d83c04e7fd0114f2e9c680a34b33c7949b1a8cf9b58fac667a46e'
SSH = ['ssh', '-n', '-i', '/public/home/zhongym2024/.ssh/id_ed25519_xiangfeng_codex',
       '-p', '22112', '-o', 'IdentitiesOnly=yes', '-o', 'BatchMode=yes',
       '-o', 'ConnectTimeout=10', '-o', 'StrictHostKeyChecking=accept-new',
       '-o', 'UserKnownHostsFile=/tmp/codex_ssh_known_hosts_%u', 'xiangfeng@10.15.88.106']
LANES = {
    '08_0': dict(job='1090719', node='ai_gpu08', gpu='GPU-a3744e02-5dbd-857b-6359-b36d56f83358', index=0),
    '08_1': dict(job='1090719', node='ai_gpu08', gpu='GPU-dcdd95f3-5897-3e70-3472-9808048285d4', index=1),
    '09_0': dict(job='1090720', node='ai_gpu09', gpu='GPU-9beaa524-9edc-c09b-3c58-43490c395fd3', index=0),
    '09_1': dict(job='1090720', node='ai_gpu09', gpu='GPU-a2d0036e-4e40-054b-6721-2bb996a4ec3c', index=1),
}


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    temporary.replace(path)


def source_hash(root):
    digest = hashlib.sha256()
    for path in sorted(root.rglob('*.py')):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def prepare():
    assert source_hash(PJ / 'sr') == EXPECTED_SOURCE, 'Source changed; do not silently change review conditions'
    EXP.mkdir(mode=0o2770)
    os.chmod(EXP, 0o2770)
    for directory in ('configs', 'runs', 'evaluations', 'status', 'logs', 'locks', 'source'):
        (EXP / directory).mkdir(mode=0o2770)
        os.chmod(EXP / directory, 0o2770)
    shutil.copytree(PJ / 'sr', EXP / 'source/sr', ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    assert source_hash(EXP / 'source/sr') == EXPECTED_SOURCE
    tasks = []

    def add(name, variant, seed, lane, steps=20000, lr=1e-4, blocks=None, purpose='paired_seed'):
        filename = {'base': 'edsr', 'imdn': 'imdn', 'swinir_light': 'swinir_light'}[variant]
        cfg = json.loads((PJ / f'configs/{filename}_realsr_x2.json').read_text())
        cfg['training'].update(seed=seed, max_steps=steps, learning_rate=lr)
        # Hold validation frequency identical across the budget/learning-rate comparisons.
        if blocks is not None:
            cfg['model'].update(n_blocks=blocks, fusion_after=[])
        write_json(EXP / 'configs' / (name + '.json'), cfg)
        tasks.append(dict(name=name, variant=variant, seed=seed, lane=lane,
                          steps=steps, learning_rate=lr, purpose=purpose))

    add('edsr_seed7', 'base', 7, '08_0')
    add('imdn_seed7', 'imdn', 7, '08_1')
    add('edsr_seed2026', 'base', 2026, '09_0')
    add('imdn_seed2026', 'imdn', 2026, '09_1')
    add('edsr_lr2e4_seed42', 'base', 42, '08_0', lr=2e-4, purpose='learning_rate_sensitivity')
    add('imdn_lr2e4_seed42', 'imdn', 42, '08_1', lr=2e-4, purpose='learning_rate_sensitivity')
    add('edsr_60k_seed42', 'base', 42, '08_0', steps=60000, purpose='budget_sensitivity_fresh_schedule')
    add('imdn_60k_seed42', 'imdn', 42, '08_1', steps=60000, purpose='budget_sensitivity_fresh_schedule')
    add('edsr_7blocks_seed42', 'base', 42, '09_0', blocks=7, purpose='approximate_parameter_match_705155_vs_694404')
    add('swinir_light_scratch_seed42', 'swinir_light', 42, '09_1', purpose='pretraining_dependence')
    write_json(EXP / 'plan.json', dict(created_utc=timestamp(), source_sha256=EXPECTED_SOURCE,
        manifest=str(MANIFEST), manifest_sha256=hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
        original_seed42_runs=str(ROOT / 'outputs/xiangfeng/realsr_v3_x2_20261202/runs'),
        rules=[
            'Fixed original data split, full-image float RGB metrics, L1 and FP32 deterministic training.',
            'Seeds 7 and 2026 supplement the already completed seed42 paired 20k runs.',
            'Changing seed changes initialization and crops together, paired identically between architectures.',
            '60k runs start randomly from step zero with a fresh 60k cosine schedule; no reinterpretation of the old 20k schedule.',
            'Learning-rate probes apply the same alternative rate to both architectures.',
            'Parameter-matched EDSR is a capacity diagnostic; its architecture also changes.',
            'Validation alone selects each checkpoint. All predeclared cells are reported, with test metrics not used to choose recipes.',
            'Only the verified holder may share a selected GPU. Other workloads are never interrupted.',
        ], tasks=tasks, lanes=LANES))
    print(json.dumps(dict(experiment=str(EXP), tasks=len(tasks), frozen_source=EXPECTED_SOURCE)))


def preflight(lane):
    assert pwd.getpwuid(os.getuid()).pw_name == 'xiangfeng'
    assert socket.gethostname().split('.')[0].replace('-', '_') == lane['node']
    scontrol = shutil.which('scontrol') or '/opt/slurm/26.05.4/bin/scontrol'
    info = subprocess.check_output([scontrol, 'show', 'job', '-d', lane['job']], text=True,
                                   env=dict(os.environ, SLURM_CONF='/etc/slurm/slurm.conf'))
    fields = dict(re.findall(r'(?<!\S)([A-Za-z][A-Za-z0-9_]*)=(\S+)', info))
    assert fields.get('UserId', '').startswith('xiangfeng(') and fields.get('JobState') == 'RUNNING'
    assert fields.get('NodeList') == lane['node']
    indices = {i for group in re.findall(r'gpu:[^\s()]*\(IDX:([^)]+)\)', info)
               for piece in group.split(',')
               for i in range(int(piece.split('-')[0]), int(piece.split('-')[-1]) + 1)}
    assert lane['index'] in indices
    rows = subprocess.check_output(['nvidia-smi', '-i', lane['gpu'],
        '--query-gpu=index,uuid,memory.free', '--format=csv,noheader,nounits'], text=True)
    row = next(csv.reader(io.StringIO(rows)))
    assert int(row[0]) == lane['index'] and row[1].strip() == lane['gpu'] and int(row[2]) >= 24000
    processes = subprocess.check_output(['nvidia-smi', '-i', lane['gpu'],
        '--query-compute-apps=pid,gpu_uuid', '--format=csv,noheader,nounits'], text=True)
    for row in csv.reader(io.StringIO(processes)):
        if len(row) != 2 or row[1].strip() != lane['gpu']:
            continue
        proc = Path('/proc') / str(int(row[0]))
        assert pwd.getpwuid(proc.stat().st_uid).pw_name == 'xiangfeng'
        assert os.readlink(proc / 'exe').removesuffix(' (deleted)') in {
            '/public/home/xiangfeng/GrabGPU/gg', '/public/home/xiangfeng/grabgpu/GrabGPU/gg'}
    assert source_hash(EXP / 'source/sr') == EXPECTED_SOURCE


def worker(lane_name):
    os.umask(0o007)
    lane = LANES[lane_name]
    plan = json.loads((EXP / 'plan.json').read_text())
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES=lane['gpu'], OMP_NUM_THREADS='4',
        OPENBLAS_NUM_THREADS='4', PYTHONDONTWRITEBYTECODE='1', PYTHONUNBUFFERED='1',
        XDG_CACHE_HOME=str(ROOT / '.cache/xiangfeng'),
        TORCH_HOME=str(ROOT / '.cache/xiangfeng/torch'),
        MPLCONFIGDIR=str(ROOT / '.cache/xiangfeng/matplotlib'))
    lane_status = EXP / 'status' / ('lane_' + lane_name + '.json')
    with (EXP / 'locks' / (lane_name + '.lock')).open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            for task in (t for t in plan['tasks'] if t['lane'] == lane_name):
                name = task['name']
                status_path = EXP / 'status' / (name + '.json')
                if status_path.exists() and json.loads(status_path.read_text()).get('status') == 'complete':
                    continue
                preflight(lane)
                write_json(lane_status, dict(status='running', task=name, **lane, pid=os.getpid(), updated_utc=timestamp()))
                write_json(status_path, dict(status='training', **task, **lane, updated_utc=timestamp()))
                run = EXP / 'runs' / name
                command = [PYTHON, '-B', '-u', '-m', 'sr.train', '--variant', task['variant'],
                    '--config', str(EXP / 'configs' / (name + '.json')), '--manifest', str(MANIFEST),
                    '--data-root', DATA, '--run-dir', str(run), '--device', 'cuda']
                if (run / 'checkpoints/last.pt').exists():
                    command.append('--resume')
                with (EXP / 'logs' / (name + '_train.log')).open('a') as log:
                    subprocess.run(command, cwd=EXP / 'source', env=environment, stdout=log,
                                   stderr=subprocess.STDOUT, check=True)
                write_json(status_path, dict(status='evaluating', **task, **lane, updated_utc=timestamp()))
                for split in ('val', 'test'):
                    output = EXP / 'evaluations' / split / name
                    if (output / 'summary.json').exists():
                        continue
                    preflight(lane)
                    command = [PYTHON, '-B', '-u', '-m', 'sr.evaluate', '--checkpoint',
                        str(run / 'checkpoints/best.pt'), '--manifest', str(MANIFEST), '--data-root', DATA,
                        '--split', split, '--device', 'cuda', '--warmup', '0', '--repeats', '1',
                        '--label', name, '--output', str(output)]
                    with (EXP / 'logs' / (name + '_' + split + '.log')).open('a') as log:
                        subprocess.run(command, cwd=EXP / 'source', env=environment, stdout=log,
                                       stderr=subprocess.STDOUT, check=True)
                write_json(status_path, dict(status='complete', **task, **lane, updated_utc=timestamp()))
                print(name, 'complete', flush=True)
            write_json(lane_status, dict(status='complete', **lane, pid=os.getpid(), updated_utc=timestamp()))
        except Exception:
            write_json(lane_status, dict(status='failed', **lane, pid=os.getpid(), updated_utc=timestamp(),
                                         traceback=traceback.format_exc()))
            raise


def launch(lane_name):
    lane = LANES[lane_name]
    script = Path(__file__).resolve()
    command = shlex.join([PYTHON, '-B', '-u', str(script), 'worker', '--lane', lane_name])
    log = EXP / 'logs' / ('lane_' + lane_name + '.log')
    node_command = '\n'.join(['umask 0007',
        'nohup ' + command + ' > ' + shlex.quote(str(log)) + ' 2>&1 < /dev/null &', 'echo worker_pid=$!'])
    remote = shlex.join(['ssh', '-n', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10',
        '-o', 'StrictHostKeyChecking=accept-new', '-o', 'UserKnownHostsFile=/tmp/codex_ssh_known_hosts_%u',
        lane['node'], shlex.join(['bash', '-lc', node_command])])
    result = subprocess.run(SSH + [shlex.join(['bash', '-lc', remote])], check=True, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=45)
    write_json(EXP / 'status' / ('launch_' + lane_name + '.json'),
               dict(**lane, launched_utc=timestamp(), stdout=result.stdout, stderr=result.stderr))
    print(lane_name, result.stdout.strip(), result.stderr.strip())


def status():
    for task in json.loads((EXP / 'plan.json').read_text())['tasks']:
        result = dict(task=task['name'])
        path = EXP / 'status' / (task['name'] + '.json')
        result['status'] = json.loads(path.read_text())['status'] if path.exists() else 'queued'
        for filename in ('train.csv', 'validation.csv'):
            path = EXP / 'runs' / task['name'] / filename
            if path.exists():
                with path.open() as stream:
                    rows = list(csv.DictReader(stream))
                if rows:
                    result[filename] = rows[-1]
        print(json.dumps(result))
    for path in sorted((EXP / 'status').glob('lane_*.json')):
        print(path.name, path.read_text().strip())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'worker', 'launch', 'status'])
    parser.add_argument('--lane', choices=LANES)
    args = parser.parse_args()
    if args.action in ('worker', 'launch') and args.lane is None:
        parser.error('--lane is required')
    {'prepare': prepare, 'worker': lambda: worker(args.lane),
     'launch': lambda: launch(args.lane), 'status': status}[args.action]()
