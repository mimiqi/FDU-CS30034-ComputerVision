"""Wait for this project's earlier lane to finish, then use its released GPU."""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def record(path, data):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(dict(data, updated_utc=datetime.now(timezone.utc).isoformat()), indent=2) + '\n')
    temporary.replace(path)


def main(experiment, lane_name):
    os.umask(0o007)
    plan = json.loads((experiment / 'plan.json').read_text())
    lane = plan['lanes'][lane_name]
    dependency = lane['wait_for_lane']
    if not dependency.startswith('imdn_') or os.environ.get('CUDA_VISIBLE_DEVICES') != lane['gpu']:
        raise ValueError('Unexpected dependency or GPU restriction')
    status = experiment / 'status' / ('controller_' + lane_name + '.json')
    identity = dict(lane=lane_name, dependency=dependency, pid=os.getpid(),
        controller_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        frozen_training_source_sha256=plan['source_sha256'])
    with (experiment / 'status' / ('controller_' + lane_name + '.lock')).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        started = time.monotonic()
        while True:
            path = experiment / 'status' / ('lane_' + dependency + '.json')
            state = json.loads(path.read_text()).get('status') if path.exists() else None
            if state == 'complete':
                break
            if state == 'failed' or time.monotonic() - started > 48 * 3600:
                record(status, dict(status='dependency_failed_or_timed_out', **identity))
                raise RuntimeError('Dependency did not finish successfully')
            record(status, dict(status='waiting_without_gpu_context', **identity))
            time.sleep(30)
        # The child acquires the shared GPU lease and performs the normal fresh
        # Slurm/UUID/process preflight. Never terminate a process to obtain it.
        record(status, dict(status='launching', **identity))
        result = subprocess.run([sys.executable, '-B', '-u', '-m', 'sr_refine.joint',
            '--experiment', str(experiment), '--lane', lane_name], cwd=experiment / 'source', env=os.environ)
        record(status, dict(status='complete' if result.returncode == 0 else 'failed',
                            returncode=result.returncode, **identity))
        if result.returncode:
            raise SystemExit(result.returncode)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', type=Path, required=True)
    parser.add_argument('--lane', required=True)
    args = parser.parse_args()
    main(args.experiment.resolve(), args.lane)
