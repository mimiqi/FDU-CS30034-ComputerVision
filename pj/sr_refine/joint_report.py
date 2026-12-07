"""Reuse common reporting and add initialization and live-module diagnostics."""
import fcntl
import json
from pathlib import Path

from .common import check_identity, record
from .report import copy_content, publish as publish_common


def publish(experiment):
    experiment = Path(experiment)
    with (experiment / 'reports/joint_publisher.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        publish_locked(experiment)


def publish_locked(experiment):
    plan = check_identity(experiment)
    publish_common(experiment)
    status = json.loads((experiment / 'reports/publisher.json').read_text())
    if status['status'] != 'complete':
        return
    destination = Path(status['published'])
    diagnostics = destination / 'module_diagnostics'
    diagnostics.mkdir(mode=0o2770, exist_ok=True)
    for task in plan['tasks']:
        source = experiment / 'runs' / task['name'] / 'module_diagnostics.csv'
        if source.exists():
            copy_content(source, diagnostics / (task['name'] + '.csv'))
    record(destination / 'initialization_audit.json', dict(status='complete',
        source_sha256=plan['source_sha256'], parents=plan['parents'],
        tasks=[{key: task[key] for key in ('name', 'seed', 'module_seed', 'parent', 'initialization')}
               for task in plan['tasks']],
        notes=['No completed EDSR weights are used as initialization.',
               *(['Screening weights and IMDN training weights are separate. Every IMDN run resets to original official weights.']
                 if any(task['family'] == 'imdn' for task in plan['tasks']) else []),
               'Per-step diagnostics describe real training batches; they do not replace full-image test metrics.']))
