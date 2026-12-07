"""Run frozen joint training through a UUID/device-minor allocation preflight.

Some Slurm extern shells expose a compact NVML index while GRES names the
underlying /dev/nvidia device. Only scheduling preflight changes here; child
training and evaluation still execute the original frozen source tree.
"""
import argparse
import csv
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
import xml.etree.ElementTree as ET


def validate_mapping(lane, info, row, device_minor, gres):
    fields = dict(re.findall(r'(?<!\S)([A-Za-z][A-Za-z0-9_]*)=(\S+)', info))
    if not (fields.get('UserId', '').startswith(lane['account'] + '(')
            and fields.get('JobState') == 'RUNNING'
            and fields.get('NodeList') == lane['node']
            and fields.get('JobId') == lane['job']):
        raise RuntimeError('Allocation identity/state changed')
    indices = {i for group in re.findall(r'gpu:[^\s()]*\(IDX:([^)]+)\)', info)
               for part in group.split(',')
               for i in range(int(part.split('-')[0]), int(part.split('-')[-1]) + 1)}
    # This adapter deliberately supports only the inspected one-device-per-line
    # GRES configuration, whose ordinal is the allocation's global GRES index.
    files = []
    for line in gres.splitlines():
        values = dict(re.findall(r'(\w+)=(\S+)', line.split('#', 1)[0]))
        if values.get('NodeName') == lane['node'] and values.get('Name') == 'gpu':
            files.append(values.get('File'))
    if not (lane['gres_index'] in indices and lane['gres_index'] < len(files)
            and files[lane['gres_index']] == '/dev/nvidia' + str(device_minor)
            and device_minor == lane['device_minor']):
        raise RuntimeError('GPU device is outside the allocated GRES mapping')
    if (int(row[0]) != lane['index'] or row[1].strip() != lane['gpu']
            or int(row[2]) < 24000):
        raise RuntimeError('UUID/index changed or insufficient free VRAM')
    return fields


def preflight(lane):
    if pwd.getpwuid(os.getuid()).pw_name != lane['account']:
        raise RuntimeError('Wrong resource account')
    if socket.gethostname().split('.')[0].replace('-', '_') != lane['node'].replace('-', '_'):
        raise RuntimeError('Wrong node')
    info = subprocess.check_output(['/opt/slurm/26.05.4/bin/scontrol', 'show', 'job', '-d', lane['job']],
        text=True, env=dict(os.environ, SLURM_CONF='/etc/slurm/slurm.conf'))
    rows = list(csv.reader(io.StringIO(subprocess.check_output(['nvidia-smi', '-i', lane['gpu'],
        '--query-gpu=index,uuid,memory.free', '--format=csv,noheader,nounits'], text=True))))
    xml = ET.fromstring(subprocess.check_output(['nvidia-smi', '-i', lane['gpu'], '-q', '-x'], text=True))
    gpu = xml.find('gpu')
    if len(rows) != 1 or gpu is None or gpu.findtext('uuid') != lane['gpu']:
        raise RuntimeError('Ambiguous GPU UUID')
    minor = int(gpu.findtext('minor_number'))
    gres = Path('/etc/slurm/gres.conf').read_text()
    fields = validate_mapping(lane, info, rows[0], minor, gres)
    sluid = fields.get('SLUID')
    if not sluid or '/' + sluid + '/' not in Path('/proc/self/cgroup').read_text():
        raise RuntimeError('SSH shell is not adopted into the target allocation')
    processes = []
    for process in gpu.findall('.//process_info'):
        pid = int(process.findtext('pid'))
        folder = Path('/proc') / str(pid)
        account = pwd.getpwuid(folder.stat().st_uid).pw_name
        args = (folder / 'cmdline').read_bytes().decode().split('\0')
        holder = '--base' in args and any(Path(a).name == 'holding.yaml' for a in args)
        if (account != lane['account'] or not holder
                or '/' + sluid + '/' not in (folder / 'cgroup').read_text()):
            raise RuntimeError(f'Actual, foreign, or unknown GPU process PID {pid}')
        processes.append(dict(pid=pid, account=account, args=args))
    return dict(lane=lane, free_mib=int(rows[0][2]), device_minor=minor,
                scontrol=info, gres=gres, processes=processes,
                controller_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', required=True, type=Path)
    parser.add_argument('--lane', required=True)
    parser.add_argument('--preflight-only', action='store_true')
    args = parser.parse_args()
    os.umask(0o007)
    sys.path.insert(0, str(args.experiment / 'source'))
    from sr_refine.common import check_identity, record
    plan = check_identity(args.experiment)
    lane = plan['lanes'][args.lane]
    if (len(lane['tasks']) != 1 or lane['controls']
            or any(t['family'] != 'edsr' for t in plan['tasks'] if t['name'] in lane['tasks'])):
        raise ValueError('This operational adapter is restricted to one EDSR cell')
    expected = lane['controller_sha256']
    if hashlib.sha256(Path(__file__).read_bytes()).hexdigest() != expected:
        raise RuntimeError('Operational adapter fingerprint changed')
    probe = preflight(lane)
    record(args.experiment / 'probes' / (args.lane + '_allocation_view.json'), probe)
    if args.preflight_only:
        print(json.dumps(probe))
        return
    # Replace only the scheduler-level preflight used by this worker. All
    # subprocesses execute frozen train/evaluate modules without this adapter.
    from sr_refine import joint
    joint.preflight = preflight
    joint.worker(args.experiment, args.lane)


if __name__ == '__main__':
    main()
