"""Allocation checks, GPU leases and native-environment command execution."""
import csv
import fcntl
import io
import json
import os
from pathlib import Path
import pwd
import re
import socket
import subprocess
import time
import traceback
from contextlib import ExitStack

ROOT = Path('/inspurfs/group/mayuexin/chenlx/CGproj')
LEASES = ROOT / 'outputs/xiangfeng/realsr_v3_x2_large_20261202/status'


def preflight(account, node, job, gpus, minimum=24000):
    assert pwd.getpwuid(os.getuid()).pw_name == account
    assert socket.gethostname().split('.')[0].replace('-', '_') == node.replace('-', '_')
    info = subprocess.check_output(['/opt/slurm/26.05.4/bin/scontrol', 'show', 'job', '-d', job],
        text=True, env=dict(os.environ, SLURM_CONF='/etc/slurm/slurm.conf'))
    fields = dict(re.findall(r'(?<!\S)([A-Za-z][A-Za-z0-9_]*)=(\S+)', info))
    assert fields.get('UserId', '').startswith(account + '(') and fields.get('JobState') == 'RUNNING'
    assert fields.get('NodeList') == node
    indices = {i for group in re.findall(r'gpu:[^\s()]*\(IDX:([^)]+)\)', info)
        for part in group.split(',') for i in range(int(part.split('-')[0]), int(part.split('-')[-1]) + 1)}
    for gpu in gpus:
        raw = subprocess.check_output(['nvidia-smi', '-i', gpu, '--query-gpu=index,uuid,memory.free',
            '--format=csv,noheader,nounits'], text=True)
        row = next(csv.reader(io.StringIO(raw)))
        assert int(row[0]) in indices and row[1].strip() == gpu and int(row[2]) >= minimum
        processes = subprocess.check_output(['nvidia-smi', '-i', gpu,
            '--query-compute-apps=pid,gpu_uuid', '--format=csv,noheader,nounits'], text=True)
        for row in csv.reader(io.StringIO(processes)):
            if len(row) != 2 or row[1].strip() != gpu:
                continue
            proc = Path('/proc') / str(int(row[0]))
            assert pwd.getpwuid(proc.stat().st_uid).pw_name == account
            executable = os.readlink(proc / 'exe').removesuffix(' (deleted)')
            argv = (proc / 'cmdline').read_bytes().decode().split('\0')
            holder = executable in {'/public/home/xiangfeng/GrabGPU/gg',
                '/public/home/xiangfeng/grabgpu/GrabGPU/gg'}
            holder |= '--base' in argv and any(Path(a).name == 'holding.yaml' for a in argv)
            assert holder, f'{gpu} contains an actual workload PID{proc.name}'


def acquire(gpus):
    stack = ExitStack()
    try:
        for gpu in sorted(gpus):
            file = stack.enter_context((LEASES / ('gpu_' + gpu + '.lock')).open('a'))
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return stack
    except BaseException:
        stack.close()
        raise


def environment(python, gpus):
    prefix = Path(python).parent.parent
    return dict(os.environ, CUDA_VISIBLE_DEVICES=','.join(gpus), OMP_NUM_THREADS='2',
        OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2', PYTHONDONTWRITEBYTECODE='1', PYTHONUNBUFFERED='1',
        TORCH_HOME=str(ROOT / '.cache/families/torch'), XDG_CACHE_HOME=str(ROOT / '.cache/wangjm'),
        MPLCONFIGDIR=str(ROOT / '.cache/wangjm/matplotlib'), PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',
        NCCL_DEBUG='WARN', LD_LIBRARY_PATH=str(prefix / 'lib/python3.10/site-packages/nvidia/cudnn/lib') + ':' + os.environ.get('LD_LIBRARY_PATH', ''))


def benchmark(experiment):
    plan = json.loads((experiment / 'plan.json').read_text())
    lane = plan['benchmark_node']
    with acquire(lane['gpus']):
        for variant in ('mambairv2', 'resshift', 'hat_l', 'atd_v2'):
            python = plan['tasks'][variant]['python']
            for world in (1, 2, 4):
                gpus = lane['gpus'][:world]
                output = experiment / 'probes' / f'{variant}_w{world}.json'
                if output.exists():
                    continue
                preflight(lane['account'], lane['node'], lane['job'], gpus)
                command = [python, '-B', '-u', '-m', 'torch.distributed.run', '--standalone',
                    '--nproc_per_node=' + str(world), '--module', 'sr_parallel.benchmark',
                    '--experiment', str(experiment), '--variant', variant, '--output', str(output)]
                if world == 4:
                    command.append('--max-frame')
                with (experiment / 'logs' / f'{variant}_benchmark_w{world}.log').open('w') as log:
                    subprocess.run(command, cwd=experiment / 'benchmark_source_v1', env=environment(python, gpus),
                        stdout=log, stderr=subprocess.STDOUT, check=True)
        print('ALL_NATIVE_BENCHMARKS_PASSED', flush=True)


def record(path, value):
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    temporary.replace(path)


def evaluations(experiment, variant, lane, python, core):
    """Independent full-image evaluations, one process per selected GPU."""
    plan = json.loads((experiment / 'plan.json').read_text())
    native = variant in ('resshift', 'mambairv2')
    run = experiment / 'runs' / variant
    config = json.loads((run / 'config.json').read_text())
    queue = []
    for split in ('val', 'test'):
        for label, filename in [('finetuned', 'best.pt'), ('initial' if native else 'pretrained', 'initial.pt')]:
            for seed in config['sampling']['final_seeds'] if native else [None]:
                output = experiment / 'evaluations' / split / (variant + '_' + label)
                if seed is not None:
                    output /= 'seed' + str(seed)
                args = [python, '-B', '-u', '-m', 'families.evaluate' if native else 'sr.evaluate',
                    '--checkpoint', str(run / 'checkpoints' / filename), '--manifest', plan['manifest'],
                    '--split', split, '--output', str(output)]
                if native:
                    args.extend(['--pretrained', plan['tasks'][variant]['pretrained'], '--seed', str(seed)])
                else:
                    args.extend(['--device', 'cuda', '--warmup', '0', '--repeats', '1', '--label', variant + '_' + label])
                if label == 'finetuned' and seed in (0, None):
                    args.append('--save-images')
                queue.append((output, args))
    active = {}

    def decorate(output):
        summary = json.loads((output / 'summary.json').read_text())
        summary['parallel_run'] = dict(execution=json.loads((run / 'parallel_execution.json').read_text()),
            migration=json.loads((run / 'migration.json').read_text()),
            selected_before_or_at_migration=summary['checkpoint_step'] <= json.loads((run / 'migration.json').read_text())['parent_step'],
            inference='One native full-image evaluator per GPU; images are not tiled or split between GPUs.')
        record(output / 'summary.json', summary)

    try:
        while queue or active:
            for gpu, (process, log, output) in list(active.items()):
                result = process.poll()
                if result is not None:
                    log.close()
                    assert result == 0, f'Evaluation failed: {output}, exit {result}'
                    decorate(output)
                    del active[gpu]
            for gpu in lane['gpus']:
                if gpu in active or not queue:
                    continue
                output, command = queue.pop(0)
                if (output / 'summary.json').exists():
                    decorate(output)
                    continue
                if output.exists():
                    # Preserve failed partial outputs rather than overwriting them.
                    output.rename(output.with_name(output.name + '_partial_' + str(time.time_ns())))
                log = (experiment / 'logs' / (variant + '_eval_' + '_'.join(output.relative_to(experiment / 'evaluations').parts) + '.log')).open('a')
                process = subprocess.Popen(command, cwd=core, env=environment(python, [gpu]),
                    stdout=log, stderr=subprocess.STDOUT)
                active[gpu] = (process, log, output)
            if active:
                time.sleep(3)
    finally:
        # If an evaluator fails, the other already-running evaluator is allowed
        # to finish while the GPU leases remain held. No unrelated PID is touched.
        for process, log, output in active.values():
            if process.wait() == 0 and (output / 'summary.json').exists():
                decorate(output)
            log.close()


def worker(experiment, variant):
    plan = json.loads((experiment / 'plan.json').read_text())
    spec = plan['tasks'][variant]
    lane = spec['parallel_lane']
    python = spec['python']
    status = experiment / 'status' / (variant + '.json')
    identity = dict(variant=variant, pid=os.getpid(), lane=lane, source=plan['parallel_source_sha256'])
    with (experiment / 'status' / (variant + '.lock')).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with acquire(lane['gpus']):
            try:
                preflight(lane['account'], lane['node'], lane['job'], lane['gpus'])
                from .common import code_hash
                assert code_hash() == plan['parallel_source_sha256']
                assert json.loads((experiment / 'probes/collective_amp.json').read_text())['status'] == 'passed'
                for world in (1, 2, 4):
                    probe = json.loads((experiment / 'probes' / f'{variant}_w{world}.json').read_text())
                    assert probe['status'] == 'passed'
                    import hashlib
                    assert probe['update_module_sha256'] == hashlib.sha256(Path(__file__).with_name('common.py').read_bytes()).hexdigest()
                record(status, dict(status='training', **identity))
                command = [python, '-B', '-u', '-m', 'torch.distributed.run', '--standalone',
                    '--nproc_per_node=' + str(len(lane['gpus'])), '--module', 'sr_parallel.train',
                    '--experiment', str(experiment), '--variant', variant]
                with (experiment / 'logs' / (variant + '_train.log')).open('a') as log:
                    subprocess.run(command, cwd=experiment / plan['parallel_source'], env=environment(python, lane['gpus']),
                        stdout=log, stderr=subprocess.STDOUT, check=True)
                record(status, dict(status='evaluating', **identity))
                evaluations(experiment, variant, lane, python, spec['core_source'])
                record(status, dict(status='complete', **identity))
            except BaseException:
                record(status, dict(status='failed', **identity, traceback=traceback.format_exc()))
                raise


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--experiment', type=Path, required=True)
    parser.add_argument('--variant')
    args = parser.parse_args()
    os.umask(0o007)
    if args.variant:
        worker(args.experiment, args.variant)
    else:
        benchmark(args.experiment)
