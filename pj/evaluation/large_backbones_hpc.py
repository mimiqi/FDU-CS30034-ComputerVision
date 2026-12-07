"""Run full-size models on a verified idle GPU across the registered allocations."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import time
import traceback

from review_backbones_hpc import LANES, SSH, preflight, timestamp, write_json

PJ = Path(__file__).resolve().parents[1]
ROOT = PJ.parent.parent
EXP = ROOT / 'outputs/xiangfeng/realsr_v3_x2_large_20261202'
REVIEW = ROOT / 'outputs/xiangfeng/realsr_v3_x2_review_20261202'
PYTHON = '/inspurfs/group/mayuexin/chenlx/miniconda3/envs/metrics/bin/python'
MANIFEST = ROOT / 'outputs/xiangfeng/realsr_v3_x2_20261202/manifests/realsr_v3_x2_seed42.json'
PRETRAINED = ROOT / 'outputs/zhongym2024/pretrained'
TASKS = {
    'hat_l': dict(lane='09_0', checkpoint='HAT-L_SRx2_ImageNet-pretrain.pth',
                  pretraining='Official HAT-L x2 ImageNet same-task pretraining and subsequent SR training; extra pretraining must be reported.'),
    'atd_v2': dict(lane='09_1', checkpoint='ATDv2_001_SRx2_finetune.pth',
                   pretraining='Official TPAMI2026 ATD v2/SR x2 checkpoint; keep distinct from the CVPR2024 v1 file with the same official basename.'),
}


def source_hash(directory):
    digest = hashlib.sha256()
    for path in sorted(directory.rglob('*.py')):
        digest.update(path.relative_to(directory).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def prepare():
    EXP.mkdir(mode=0o2770)
    os.chmod(EXP, 0o2770)
    for name in ('configs', 'source', 'scripts', 'logs', 'runs', 'evaluations', 'status', 'probes'):
        (EXP / name).mkdir(mode=0o2770)
        os.chmod(EXP / name, 0o2770)
    shutil.copytree(PJ / 'sr', EXP / 'source/sr', ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    shutil.copyfile(PJ / 'evaluation/probe_large_backbones.py', EXP / 'scripts/probe.py')
    for variant in TASKS:
        shutil.copyfile(PJ / 'configs' / (variant + '_realsr_x2.json'), EXP / 'configs' / (variant + '.json'))
    write_json(EXP / 'plan.json', dict(created_utc=timestamp(), tasks=TASKS,
        source_sha256=source_hash(EXP / 'source/sr'), manifest=str(MANIFEST),
        manifest_sha256=hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
        protocol='20k RealSR fine-tuning, seed42, LR64, batch8, Adam1e-4 cosine to1e-6, L1, full-image RGB float, no tiles or TTA.',
        gate='Select a verified idle registered GPU across allocations; recheck before training and evaluation. Review dependency is optional.',
        inference_memory='No spatial tiles: preserve global channel/dictionary operations. If full-image probe fails, stop for a measured implementation fix.',
        note='HAT-L/ATDv2 parameter counts and pretraining differ. This compares adaptation results and does not isolate architecture alone.'))
    print(EXP)


def worker(variant, lane_name=None, wait_review=False):
    os.umask(0o007)
    task = dict(TASKS[variant])
    if lane_name is not None:
        task['lane'] = lane_name
    lane = LANES[task['lane']]
    status = EXP / 'status' / (variant + '.json')
    plan = json.loads((EXP / 'plan.json').read_text())
    model_source = plan.get('model_sources', {}).get(variant,
                        dict(directory='source', sha256=plan['source_sha256']))
    source = EXP / model_source['directory']
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES=lane['gpu'], OMP_NUM_THREADS='4',
        OPENBLAS_NUM_THREADS='4', PYTHONDONTWRITEBYTECODE='1', PYTHONUNBUFFERED='1',
        XDG_CACHE_HOME=str(ROOT / '.cache/xiangfeng'), TORCH_HOME=str(ROOT / '.cache/xiangfeng/torch'),
        MPLCONFIGDIR=str(ROOT / '.cache/xiangfeng/matplotlib'))
    if variant == 'atd_v2':
        # Largest-frame probe passed; the first mixed-size validation exhausted
        # contiguous cached blocks with 7.72 GiB reserved but unallocated.
        # This is per-process allocator policy and does not change model math.
        environment['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
    with (EXP / 'status' / (variant + '.lock')).open('a') as lock, \
            (EXP / 'status' / ('gpu_' + lane['gpu'] + '.lock')).open('a') as gpu_lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(gpu_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

        def state(phase, **extra):
            write_json(status, dict(status=phase, variant=variant, **task, **lane,
                                    pid=os.getpid(), updated_utc=timestamp(), **extra))

        def run(command, label):
            with (EXP / 'logs' / (variant + '_' + label + '.log')).open('a') as log:
                subprocess.run(command, cwd=source, env=environment, stdout=log,
                               stderr=subprocess.STDOUT, check=True)

        try:
            start = time.monotonic()
            review_status = REVIEW / 'status' / ('lane_' + task['lane'] + '.json')
            if wait_review:
                state('waiting_for_review')
            while wait_review:
                if review_status.exists():
                    previous = json.loads(review_status.read_text())
                    if previous['status'] == 'failed':
                        raise RuntimeError('Review lane failed; inspect it before assigning another workload')
                    if previous['status'] == 'complete':
                        break
                if time.monotonic() - start > 8 * 3600:
                    raise TimeoutError('Review gate exceeded eight hours')
                time.sleep(30)
            state('waiting_for_weights')
            weight = PRETRAINED / task['checkpoint']
            metadata = weight.with_suffix(weight.suffix + '.json')
            while not (weight.exists() and metadata.exists()):
                if time.monotonic() - start > 8 * 3600:
                    raise TimeoutError('Weight download gate exceeded eight hours')
                time.sleep(30)
            expected = json.loads(metadata.read_text())
            assert hashlib.sha256(weight.read_bytes()).hexdigest() == expected['sha256']
            assert source_hash(source / 'sr') == model_source['sha256']
            preflight(lane)
            probe = EXP / 'probes' / (variant + '.json')
            if not probe.exists():
                state('gpu_probe')
                run([PYTHON, '-B', '-u', str(EXP / 'scripts/probe.py'), '--source', str(source),
                     '--config', str(EXP / 'configs' / (variant + '.json')), '--manifest', str(MANIFEST),
                     '--pretrained', str(weight), '--variant', variant, '--output', str(probe)], 'probe')
            checked = json.loads(probe.read_text())
            assert checked['status'] == 'passed' and checked['source_sha256'] == model_source['sha256']
            assert checked['initialization']['sha256'] == expected['sha256']
            preflight(lane)
            state('training')
            train_dir = EXP / 'runs' / variant
            write_json(EXP / 'status' / (variant + '_execution.json'),
                dict(variant=variant, lane=task['lane'], **lane,
                     source_sha256=model_source['sha256'],
                     pytorch_cuda_alloc_conf=environment.get('PYTORCH_CUDA_ALLOC_CONF'),
                     omp_num_threads=environment['OMP_NUM_THREADS'],
                     openblas_num_threads=environment['OPENBLAS_NUM_THREADS'],
                     updated_utc=timestamp()))
            command = [PYTHON, '-B', '-u', '-m', 'sr.train', '--config', str(EXP / 'configs' / (variant + '.json')),
                       '--manifest', str(MANIFEST), '--variant', variant, '--run-dir', str(train_dir), '--device', 'cuda']
            command += ['--resume'] if (train_dir / 'checkpoints/last.pt').exists() else ['--pretrained', str(weight)]
            run(command, 'train')
            state('evaluating')
            for split in ('val', 'test'):
                for checkpoint_name, label in [('best.pt', variant + '_finetuned'), ('initial.pt', variant + '_pretrained')]:
                    output = EXP / 'evaluations' / split / label
                    if (output / 'summary.json').exists():
                        continue
                    preflight(lane)
                    command = [PYTHON, '-B', '-u', '-m', 'sr.evaluate', '--checkpoint',
                               str(train_dir / 'checkpoints' / checkpoint_name), '--manifest', str(MANIFEST),
                               '--split', split, '--output', str(output), '--device', 'cuda',
                               '--warmup', '0', '--repeats', '1', '--label', label]
                    if checkpoint_name == 'best.pt':
                        command.append('--save-images')
                    run(command, split + '_' + label)
            state('complete')
        except Exception:
            state('failed', traceback=traceback.format_exc())
            raise


def choose_lane(variant, lane_name=None):
    """Probe only registered allocations; never infer availability from a job ID alone."""
    choices = [lane_name] if lane_name else list(LANES)
    failures = {}
    for name in choices:
        lane = LANES[name]
        lease = EXP / 'status' / ('gpu_' + lane['gpu'] + '.lock')
        code = '\n'.join(['import sys, fcntl', 'from pathlib import Path',
            'sys.path.insert(0, ' + repr(str(PJ / 'evaluation')) + ')',
            'from review_backbones_hpc import preflight, LANES',
            'path = Path(' + repr(str(lease)) + ')',
            'lease = path.open("r") if path.exists() else None',
            'if lease: fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)',
            'preflight(LANES[' + repr(name) + '])', 'print("GPU_PREFLIGHT_READY")'])
        remote = shlex.join(['ssh', '-n', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10',
            '-o', 'StrictHostKeyChecking=accept-new',
            '-o', 'UserKnownHostsFile=/tmp/codex_ssh_known_hosts_%u', lane['node'],
            shlex.join([PYTHON, '-B', '-c', code])])
        result = subprocess.run(SSH + [shlex.join(['bash', '-lc', remote])],
                                text=True, capture_output=True, timeout=45)
        if result.returncode == 0 and 'GPU_PREFLIGHT_READY' in result.stdout:
            return name
        failures[name] = (result.stdout + result.stderr)[-1500:]
    raise RuntimeError('No verified idle registered GPU: ' + json.dumps(failures))


def launch(variant, lane_name=None, wait_review=False):
    status = EXP / 'status' / (variant + '.json')
    if status.exists() and json.loads(status.read_text())['status'] not in ('failed',):
        raise RuntimeError('A worker already exists for this variant; leave its process and outputs intact')
    lane_name = choose_lane(variant, lane_name)
    lane = LANES[lane_name]
    command = [PYTHON, '-B', '-u', str(Path(__file__).resolve()), 'worker',
               '--variant', variant, '--lane', lane_name]
    if wait_review:
        command.append('--wait-review')
    command = shlex.join(command)
    log = EXP / 'logs' / (variant + '_worker.log')
    node_command = '\n'.join(['umask 0007', 'nohup ' + command + ' >> ' + shlex.quote(str(log))
                              + ' 2>&1 < /dev/null &', 'echo worker_pid=$!'])
    remote = shlex.join(['ssh', '-n', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10',
                        '-o', 'StrictHostKeyChecking=accept-new',
                        '-o', 'UserKnownHostsFile=/tmp/codex_ssh_known_hosts_%u', lane['node'],
                        shlex.join(['bash', '-lc', node_command])])
    result = subprocess.run(SSH + [shlex.join(['bash', '-lc', remote])], check=True,
                            text=True, capture_output=True, timeout=45)
    write_json(EXP / 'status' / (variant + '_latest_launch.json'),
               dict(variant=variant, lane=lane_name, **lane, wait_review=wait_review,
                    launched_utc=timestamp(), stdout=result.stdout, stderr=result.stderr))
    print(variant, result.stdout.strip(), result.stderr.strip())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'worker', 'launch', 'available'])
    parser.add_argument('--variant', choices=TASKS)
    parser.add_argument('--lane', choices=LANES, help='Otherwise launch selects a verified idle registered GPU')
    parser.add_argument('--wait-review', action='store_true', help='Optional legacy dependency; fresh GPU preflight always applies')
    args = parser.parse_args()
    if args.action != 'prepare' and args.variant is None:
        parser.error('--variant is required')
    {'prepare': prepare, 'worker': lambda: worker(args.variant, args.lane, args.wait_review),
     'launch': lambda: launch(args.variant, args.lane, args.wait_review),
     'available': lambda: print(json.dumps(dict(variant=args.variant,
         lane=choose_lane(args.variant, args.lane))))}[args.action]()
