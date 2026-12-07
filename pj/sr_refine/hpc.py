"""One serial experiment queue per verified GPU; never stop existing workloads."""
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
import socket
import subprocess
import sys
import traceback
import xml.etree.ElementTree as ET

from .common import check_identity, code_hash, record

ROOT = Path('/inspurfs/group/mayuexin/chenlx/CGproj')
LEASES = ROOT / 'outputs/xiangfeng/realsr_v3_x2_large_20261202/status'


def preflight(lane):
    if pwd.getpwuid(os.getuid()).pw_name != lane['account']:
        raise RuntimeError('Wrong resource account')
    if socket.gethostname().split('.')[0].replace('-', '_') != lane['node'].replace('-', '_'):
        raise RuntimeError('Wrong node')
    info = subprocess.check_output(['/opt/slurm/26.05.4/bin/scontrol', 'show', 'job', '-d', lane['job']],
        text=True, env=dict(os.environ, SLURM_CONF='/etc/slurm/slurm.conf'))
    fields = dict(re.findall(r'(?<!\S)([A-Za-z][A-Za-z0-9_]*)=(\S+)', info))
    if not (fields.get('UserId', '').startswith(lane['account'] + '(') and
            fields.get('JobState') == 'RUNNING' and fields.get('NodeList') == lane['node']):
        raise RuntimeError('Allocation account/state/node changed')
    indices = {i for group in re.findall(r'gpu:[^\s()]*\(IDX:([^)]+)\)', info)
        for part in group.split(',') for i in range(int(part.split('-')[0]), int(part.split('-')[-1]) + 1)}
    if lane['index'] not in indices:
        raise RuntimeError('GPU outside allocation')
    row = next(csv.reader(io.StringIO(subprocess.check_output(['nvidia-smi', '-i', lane['gpu'],
        '--query-gpu=index,uuid,memory.free', '--format=csv,noheader,nounits'], text=True))))
    if int(row[0]) != lane['index'] or row[1].strip() != lane['gpu'] or int(row[2]) < 24000:
        raise RuntimeError('UUID/index mismatch or insufficient free VRAM')
    xml = ET.fromstring(subprocess.check_output(['nvidia-smi', '-i', lane['gpu'], '-q', '-x'], text=True))
    processes = []
    for proc in xml.findall('.//process_info'):
        pid = int(proc.findtext('pid'))
        path = Path('/proc') / str(pid)
        account = pwd.getpwuid(path.stat().st_uid).pw_name
        executable = os.readlink(path / 'exe').removesuffix(' (deleted)')
        args = (path / 'cmdline').read_bytes().decode().split('\0')
        holder = executable in {'/public/home/xiangfeng/GrabGPU/gg',
                                '/public/home/xiangfeng/grabgpu/GrabGPU/gg'}
        holder |= '--base' in args and any(Path(a).name == 'holding.yaml' for a in args)
        # Explicitly inspected lightweight allocation holders can be registered
        # by path+fingerprint+allocation+physical index; never infer from a name.
        for known in lane.get('known_holders', []):
            if known['path'] not in args:
                continue
            def option(flag):
                return args[args.index(flag) + 1] if flag in args and args.index(flag) + 1 < len(args) else None
            holder |= (hashlib.sha256(Path(known['path']).read_bytes()).hexdigest() == known['sha256']
                       and option('--allocation-id') == lane['job']
                       and option('--physical-gpu') == str(lane['index'])
                       and option('--megabytes') is not None and 1 <= int(option('--megabytes')) <= 1024)
        if account != lane['account'] or not holder:
            raise RuntimeError(f'GPU contains an actual or unknown process PID {pid}; skipping')
        processes.append(dict(pid=pid, executable=executable, account=account))
    return dict(lane=lane, free_mib=int(row[2]), processes=processes, scontrol=info)


def child_environment(lane):
    cache = ROOT / '.cache' / lane['account']
    return dict(os.environ, CUDA_VISIBLE_DEVICES=lane['gpu'], OMP_NUM_THREADS='2',
        OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2', PYTHONDONTWRITEBYTECODE='1',
        PYTHONUNBUFFERED='1', CUBLAS_WORKSPACE_CONFIG=':4096:8',
        XDG_CACHE_HOME=str(cache), TORCH_HOME=str(cache / 'torch'),
        MPLCONFIGDIR=str(cache / 'matplotlib'))


def worker(experiment, lane_name):
    os.umask(0o007)
    experiment = Path(experiment)
    plan = check_identity(experiment)
    lane = plan['lanes'][lane_name]
    identity = dict(lane=lane, pid=os.getpid(), source_sha256=code_hash())
    status = experiment / 'status' / ('lane_' + lane_name + '.json')
    with (experiment / 'status' / ('lane_' + lane_name + '.lock')).open('a') as local_lock, (
            LEASES / ('gpu_' + lane['gpu'] + '.lock')).open('a') as gpu_lock:
        fcntl.flock(local_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(gpu_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            probe = preflight(lane)
            record(experiment / 'probes' / ('lane_' + lane_name + '_preflight.json'), probe)

            def execute(module, arguments, label):
                preflight(lane)
                command = [plan['python'], '-B', '-u', '-m', module,
                           '--experiment', str(experiment), *arguments]
                with (experiment / 'logs' / (label + '.log')).open('a') as log:
                    subprocess.run(command, cwd=experiment / 'source', env=child_environment(lane),
                                   stdout=log, stderr=subprocess.STDOUT, check=True)

            for name in lane['controls']:
                control = next(c for c in plan['controls'] if c['name'] == name)
                record(status, dict(status='inference_controls', name=name, **identity))
                execute('sr_refine.evaluate', ['--name', name, '--split', 'val'], name + '_val')
                if not control.get('window'):
                    execute('sr_refine.evaluate', ['--name', name, '--split', 'test'], name + '_test')
            if lane_name == '3':
                controls = [c for c in plan['controls'] if c.get('window')]
                measured = [(json.loads((experiment / 'evaluations/val' / c['name'] / 'summary.json').read_text()), c)
                            for c in controls]
                summary, selected = max(measured, key=lambda item: (item[0]['psnr_rgb_db'], -item[1]['window']))
                record(experiment / 'reports/inference_window_selection.json',
                    dict(rule='highest validation RGB PSNR; smallest window breaks ties',
                         selected=selected, validation_psnr=summary['psnr_rgb_db'],
                         candidates=[dict(name=c['name'], window=c['window'], psnr=s['psnr_rgb_db'])
                                     for s, c in measured], test_used_for_selection=False))
                execute('sr_refine.evaluate', ['--name', selected['name'], '--split', 'test'],
                        selected['name'] + '_test')
            for name in lane['tasks']:
                task_status = experiment / 'status' / (name + '.json')
                if task_status.exists() and json.loads(task_status.read_text()).get('status') == 'complete':
                    continue
                record(status, dict(status='training', task=name, **identity))
                execute('sr_refine.train', ['--task', name], name + '_train')
                record(task_status, dict(status='evaluating', name=name, **identity))
                for split in ('val', 'test'):
                    execute('sr_refine.evaluate', ['--name', name, '--split', split], name + '_' + split)
                record(task_status, dict(status='complete', name=name, **identity))
                print(name, 'complete', flush=True)
            record(status, dict(status='complete', **identity))
            # Each worker tries once; the last finished worker can publish all results.
            from .report import publish
            publish(experiment)
        except BaseException:
            record(status, dict(status='failed', **identity, traceback=traceback.format_exc()))
            raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', type=Path, required=True)
    parser.add_argument('--lane', required=True)
    args = parser.parse_args()
    worker(args.experiment, args.lane)
