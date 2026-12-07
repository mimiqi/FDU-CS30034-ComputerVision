"""Run independently pinned diffusion/state-space experiments on registered GPUs."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import traceback

from review_backbones_hpc import LANES, SSH, preflight, timestamp, write_json

ROOT = Path('/inspurfs/group/mayuexin/chenlx/CGproj')
PJ = ROOT / 'FDU-CS30034-ComputerVision/pj'
EXP = ROOT / 'outputs/xiangfeng/realsr_v3_x2_families_20261202'
LEASES = ROOT / 'outputs/xiangfeng/realsr_v3_x2_large_20261202/status'
PRETRAINED = ROOT / 'outputs/zhongym2024/pretrained'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_sha(root):
    digest = hashlib.sha256()
    for name in ('families', 'sr'):
        for path in sorted((root / name).rglob('*.py')):
            digest.update(path.relative_to(root).as_posix().encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


def worker(family):
    os.umask(0o007)
    plan = read(EXP / 'plan.json')
    lane_name = plan['tasks'][family]['lane']
    lane = LANES[lane_name]
    model_source = plan['model_sources'][family]
    source = EXP / model_source['directory']
    config = EXP / 'configs' / (family + '.json')
    prefix = ROOT / '.envs' / ('resshift_realsr' if family == 'resshift' else 'mambair_realsr')
    python = str(prefix / 'bin/python')
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES=lane['gpu'], OMP_NUM_THREADS='4',
        OPENBLAS_NUM_THREADS='4', PYTHONDONTWRITEBYTECODE='1', PYTHONUNBUFFERED='1',
        XDG_CACHE_HOME=str(ROOT / '.cache/xiangfeng'), TORCH_HOME=str(ROOT / '.cache/families/torch'),
        MPLCONFIGDIR=str(ROOT / '.cache/xiangfeng/matplotlib'),
        PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',
        LD_LIBRARY_PATH=str(prefix / 'lib/python3.10/site-packages/nvidia/cudnn/lib') + ':' + os.environ.get('LD_LIBRARY_PATH', ''))
    with (EXP / 'status' / (family + '.lock')).open('a') as lock, \
            (LEASES / ('gpu_' + lane['gpu'] + '.lock')).open('a') as gpu_lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(gpu_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

        def state(phase, **extra):
            write_json(EXP / 'status' / (family + '.json'), dict(status=phase, family=family,
                lane=lane_name, **lane, pid=os.getpid(), updated_utc=timestamp(), **extra))

        def run(command, label):
            with (EXP / 'logs' / (family + '_' + label + '.log')).open('a') as log:
                subprocess.run(command, cwd=source, env=environment, stdout=log,
                    stderr=subprocess.STDOUT, check=True)

        try:
            assert source_sha(source) == model_source['sha256']
            assert sha(Path(plan['manifest'])) == plan['manifest_sha256']
            probe = read(EXP / 'probes' / (family + '.json'))
            assert probe['status'] == 'passed' and probe['family_source_sha256'] == model_source['sha256']
            assert probe['config_sha256'] == sha(config)
            preflight(lane)
            write_json(EXP / 'status' / (family + '_execution.json'), dict(family=family,
                lane=lane_name, **lane, source=model_source, config_sha256=sha(config),
                environment={k: environment[k] for k in ('CUDA_VISIBLE_DEVICES', 'LD_LIBRARY_PATH',
                    'PYTORCH_CUDA_ALLOC_CONF', 'OMP_NUM_THREADS', 'TORCH_HOME')},
                probe_sha256=sha(EXP / 'probes' / (family + '.json')), updated_utc=timestamp()))
            run_dir = EXP / 'runs' / family
            state('training')
            command = [python, '-B', '-u', '-m', 'families.train', '--config', str(config),
                '--manifest', plan['manifest'], '--pretrained', str(PRETRAINED), '--run-dir', str(run_dir)]
            if (run_dir / 'checkpoints/last.pt').exists():
                command.append('--resume')
            run(command, 'train')
            for split in ('val', 'test'):
                for label, checkpoint in [('finetuned', 'best.pt'), ('initial', 'initial.pt')]:
                    for seed in read(config)['sampling']['final_seeds']:
                        output = EXP / 'evaluations' / split / (family + '_' + label) / ('seed' + str(seed))
                        if (output / 'summary.json').exists():
                            continue
                        preflight(lane)
                        state('evaluating', split=split, checkpoint=label, sampling_seed=seed)
                        command = [python, '-B', '-u', '-m', 'families.evaluate', '--checkpoint',
                            str(run_dir / 'checkpoints' / checkpoint), '--manifest', plan['manifest'],
                            '--pretrained', str(PRETRAINED), '--split', split, '--seed', str(seed), '--output', str(output)]
                        if label == 'finetuned' and seed == 0:
                            command.append('--save-images')
                        run(command, split + '_' + label + '_seed' + str(seed))
            state('complete')
        except Exception:
            state('failed', traceback=traceback.format_exc())
            raise


def launch(family):
    plan = read(EXP / 'plan.json')
    lane = LANES[plan['tasks'][family]['lane']]
    status = EXP / 'status' / (family + '.json')
    if status.exists() and read(status)['status'] != 'failed':
        raise RuntimeError('Existing worker status must be inspected: ' + str(status))
    prefix = ROOT / '.envs' / ('resshift_realsr' if family == 'resshift' else 'mambair_realsr')
    script = EXP / 'scripts/family_backbones_hpc.py'
    assert script.is_file(), 'Freeze worker script and its review_backbones_hpc dependency first'
    remote = 'umask 007\nnohup ' + shlex.join([str(prefix / 'bin/python'), '-B', '-u', str(script),
        'worker', family, '--experiment', str(EXP)]) + ' > ' + shlex.quote(str(EXP / 'logs' / (family + '_worker.log'))) + ' 2>&1 < /dev/null &\necho $!'
    nested = shlex.join(['ssh', '-n', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10',
        '-o', 'StrictHostKeyChecking=accept-new', '-o', 'UserKnownHostsFile=/tmp/codex_ssh_known_hosts_%u',
        lane['node'], shlex.join(['bash', '-lc', remote])])
    subprocess.run(SSH + [shlex.join(['bash', '-lc', nested])], check=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['worker', 'launch'])
    parser.add_argument('family', choices=['resshift', 'mambairv2'])
    parser.add_argument('--experiment', type=Path, default=EXP)
    args = parser.parse_args()
    EXP = args.experiment.resolve()
    (worker if args.action == 'worker' else launch)(args.family)
