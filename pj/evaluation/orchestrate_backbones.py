"""Monitor authorized runs, resume SwinIR, then evaluate frozen validation selections."""
import concurrent.futures
import csv
import fcntl
import hashlib
import json
import os
import shlex
import subprocess
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

PJ = Path(__file__).resolve().parents[1]
ROOT = PJ.parent.parent
EXP = ROOT / 'outputs/xiangfeng/realsr_v3_x2_20261202'
CPU = ROOT / 'outputs/zhongym2024/realsr_v3_x2_20261202'
LOG = ROOT / 'logs/zhongym2024'
PYTHON = '/inspurfs/group/mayuexin/chenlx/miniconda3/envs/metrics/bin/python'
MANIFEST = EXP / 'manifests/realsr_v3_x2_seed42.json'
DATA = '/storage/group/4dvlab/chenlx/CGproj/data/RealSR_V3_x2'
JOBS = {
    'imdn': ('1090719', 'ai_gpu08', 'GPU-a3744e02-5dbd-857b-6359-b36d56f83358'),
    'swinir_light': ('1090720', 'ai_gpu09', 'GPU-9beaa524-9edc-c09b-3c58-43490c395fd3'),
    'base': ('1090721', 'ai_gpu10', 'GPU-973be69d-3bca-3b0b-670a-0b8f226d7db2'),
}
SSH = ['ssh', '-n', '-i', '/public/home/zhongym2024/.ssh/id_ed25519_xiangfeng_codex',
       '-p', '22112', '-o', 'IdentitiesOnly=yes', '-o', 'BatchMode=yes',
       '-o', 'ConnectTimeout=10', '-o', 'ServerAliveInterval=15', '-o', 'ServerAliveCountMax=3',
       '-o', 'StrictHostKeyChecking=accept-new', '-o', 'UserKnownHostsFile=/tmp/codex_ssh_known_hosts_%u',
       'xiangfeng@10.15.88.106']


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def read_csv(path):
    with path.open() as handle:
        return list(csv.DictReader(handle))


def file_hash(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def on_node(variant, commands, log):
    job, node, gpu = JOBS[variant]
    gate = """import re,subprocess,sys
d=subprocess.check_output(['scontrol','show','job','-d',sys.argv[1]],text=True)
f=dict(re.findall(r'(?<!\\S)([A-Za-z][A-Za-z0-9_]*)=(\\S+)',d))
assert f.get('UserId','').startswith('xiangfeng(')
assert f.get('JobState')=='RUNNING' and f.get('NodeList')==sys.argv[2]
indices={i for g in re.findall(r'gpu:[^\\s()]*\\(IDX:([^)]+)\\)',d) for p in g.split(',') for i in range(int(p.split('-')[0]),int(p.split('-')[-1])+1)}
assert 0 in indices
"""
    preflight = """import csv,io,os,pwd,subprocess
from pathlib import Path
gpu=os.environ['CUDA_VISIBLE_DEVICES']
assert pwd.getpwuid(os.getuid()).pw_name=='xiangfeng'
free=int(subprocess.check_output(['nvidia-smi','-i',gpu,'--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
assert free>=20000, free
s=subprocess.check_output(['nvidia-smi','-i',gpu,'--query-compute-apps=pid,gpu_uuid','--format=csv,noheader,nounits'],text=True)
for r in csv.reader(io.StringIO(s)):
 if len(r)!=2 or r[1].strip()!=gpu: continue
 p=Path('/proc')/str(int(r[0]))
 assert pwd.getpwuid(p.stat().st_uid).pw_name=='xiangfeng'
 assert os.readlink(p/'exe') in {'/public/home/xiangfeng/GrabGPU/gg','/public/home/xiangfeng/grabgpu/GrabGPU/gg'}
"""
    environment = ['set -e', 'umask 0007',
        'export CUDA_VISIBLE_DEVICES=' + shlex.quote(gpu),
        'export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1',
        'export XDG_CACHE_HOME=' + shlex.quote(str(ROOT / '.cache/xiangfeng')),
        'export TORCH_HOME="$XDG_CACHE_HOME/torch" MPLCONFIGDIR="$XDG_CACHE_HOME/matplotlib"',
        'cd ' + shlex.quote(str(PJ)), shlex.join([PYTHON, '-B', '-c', preflight])]
    node_command = '\n'.join(environment + commands)
    nested = shlex.join(['ssh', '-n', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10',
        '-o', 'StrictHostKeyChecking=accept-new', '-o', 'UserKnownHostsFile=/tmp/codex_ssh_known_hosts_%u',
        node, shlex.join(['bash', '-lc', node_command])])
    remote = 'set -e\n' + shlex.join(['python3', '-c', gate, job, node]) + '\n' + nested
    with log.open('w') as handle:
        subprocess.run(SSH + [shlex.join(['bash', '-lc', remote])], stdin=subprocess.DEVNULL,
                       stdout=handle, stderr=subprocess.STDOUT, check=True, timeout=7200)


def evaluate_model(variant):
    run = EXP / 'runs' / variant
    label = 'edsr_retrained' if variant == 'base' else variant + '_finetuned'
    plans = [(split, 'best.pt', label) for split in ('val', 'test')]
    if variant != 'base':
        plans += [(split, 'initial.pt', variant + '_pretrained') for split in ('val', 'test')]
    paths = {}
    for split, checkpoint, method in plans:
        output = EXP / 'evaluations' / split / method
        source = run / 'checkpoints' / checkpoint
        summary = output / 'summary.json'
        if summary.exists():
            previous = json.loads(summary.read_text())
            assert previous['checkpoint_sha256'] == file_hash(source)
        else:
            if output.exists():
                output = output.with_name(output.name + '_retry_' + str(time.time_ns()))
            write_json(EXP / 'evaluation_status' / (variant + '.json'),
                {'status': 'running', 'split': split, 'method': method, 'output': str(output)})
            command = shlex.join([PYTHON, '-B', '-u', '-m', 'sr.evaluate',
                '--manifest', str(MANIFEST), '--data-root', DATA, '--checkpoint', str(source),
                '--split', split, '--device', 'cuda', '--warmup', '0', '--repeats', '1',
                '--save-images', '--label', method, '--output', str(output)])
            on_node(variant, [command], LOG / f'evaluate_{split}_{method}.log')
        paths[split + '/' + method] = str(output)
    write_json(EXP / 'evaluation_status' / (variant + '.json'), {'status': 'complete', 'paths': paths})
    return paths


def main():
    lock = (CPU / 'orchestrator.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    state = {'status': 'monitoring', 'started_utc': datetime.now(timezone.utc).isoformat(), 'evaluations': {}}
    state_path = CPU / 'orchestration_status.json'
    commands = json.loads((CPU / 'runtime_commands.json').read_text())
    futures = {}
    resumed = False
    deadline = time.monotonic() + 4 * 3600
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            while len(state['evaluations']) < len(JOBS):
                if time.monotonic() > deadline:
                    raise TimeoutError('Orchestration exceeded four hours')
                statuses = {}
                for variant in JOBS:
                    status = json.loads((EXP / 'status' / (variant + '.json')).read_text())
                    statuses[variant] = status['status']
                    if status['status'] == 'failed':
                        raise RuntimeError(f'{variant} training failed: {status}')
                    if variant == 'swinir_light' and status['status'] == 'phase_complete' and status['stop_after'] == 5000 and not resumed:
                        validation = read_csv(EXP / 'runs/swinir_light/validation.csv')
                        gain = max(float(r['psnr_rgb_db']) for r in validation) - float(validation[0]['psnr_rgb_db'])
                        assert gain > .01, 'No validation gain: inspect before extending training'
                        source = EXP / 'runs/swinir_light/checkpoints/best.pt'
                        target = source.with_name('phase5000_best.pt')
                        if not target.exists():
                            import shutil
                            shutil.copyfile(source, target)
                        with (LOG / 'resume_swinir_light_20000.log').open('w') as handle:
                            subprocess.run(['bash', '-c', commands['swinir_resume20000']], stdout=handle,
                                           stderr=subprocess.STDOUT, check=True, timeout=90)
                        resumed = True
                    if status['status'] == 'phase_complete' and status['stop_after'] == 20000 and variant not in futures:
                        assert int(read_csv(EXP / 'runs' / variant / 'train.csv')[-1]['step']) == 20000
                        futures[variant] = pool.submit(evaluate_model, variant)
                for variant, future in futures.items():
                    if future.done() and variant not in state['evaluations']:
                        state['evaluations'][variant] = future.result()
                state['training'] = statuses
                state['updated_utc'] = datetime.now(timezone.utc).isoformat()
                write_json(state_path, state)
                progress = {}
                for variant in JOBS:
                    item = {'status': statuses[variant]}
                    for filename in ('train.csv', 'validation.csv'):
                        path = EXP / 'runs' / variant / filename
                        if path.exists():
                            rows = read_csv(path)
                            if rows:
                                item['step' if filename == 'train.csv' else 'val_step'] = rows[-1]['step']
                                if filename == 'validation.csv':
                                    item['val_psnr'] = round(float(rows[-1]['psnr_rgb_db']), 4)
                    path = EXP / 'evaluation_status' / (variant + '.json')
                    if path.exists():
                        item['evaluation'] = json.loads(path.read_text())
                        if item['evaluation']['status'] == 'running':
                            images = Path(item['evaluation']['output']) / 'images'
                            item['evaluation_images'] = sum(1 for _ in images.rglob('*.png')) if images.exists() else 0
                    progress[variant] = item
                print(json.dumps(progress), flush=True)
                if len(state['evaluations']) < len(JOBS):
                    time.sleep(30)
        benchmark = EXP / 'fixed256_inference.json'
        if not benchmark.exists():
            arguments = [PYTHON, '-B', '-u', 'evaluation/benchmark_inference.py', '--checkpoints']
            arguments += [name + '=' + str(EXP / 'runs' / name / 'checkpoints/best.pt') for name in JOBS]
            arguments += ['--output', str(benchmark)]
            on_node('imdn', [shlex.join(arguments)], LOG / 'fixed256_inference.log')
        env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2',
                   MPLCONFIGDIR=str(ROOT / '.cache/zhongym2024/matplotlib'))
        for split in ('val', 'test'):
            output = CPU / ('validation_report' if split == 'val' else 'test_report')
            if output.exists():
                assert (output / 'report.json').exists()
                continue
            baseline = CPU / 'evaluations' / ('bicubic_val' if split == 'val' else 'bicubic')
            assert (baseline / 'summary.json').exists()
            paths = [str(baseline)] + [path for result in state['evaluations'].values()
                                      for key, path in result.items() if key.startswith(split + '/')]
            command = [PYTHON, '-B', 'evaluation/report_backbones.py', '--evaluations', *paths,
                '--manifest', str(MANIFEST), '--data-root', DATA, '--runs',
                *[str(EXP / 'runs' / name) for name in JOBS], '--output', str(output)]
            with (LOG / (split + '_report.log')).open('w') as handle:
                subprocess.run(command, cwd=PJ, env=env, stdout=handle, stderr=subprocess.STDOUT,
                               check=True, timeout=1800)
        state['status'] = 'complete'
        write_json(state_path, state)
    except BaseException:
        state['status'] = 'failed'
        state['error'] = traceback.format_exc()
        write_json(state_path, state)
        raise


if __name__ == '__main__':
    main()
