"""Frozen source, manifest and configuration identity for the HAT mechanism study."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from sr.utils import file_hash, write_json


def tree_hash(root):
    digest = hashlib.sha256()
    for path in sorted(Path(root).rglob('*.py')):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def code_hash():
    root = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    for name in ('sr', 'sr_lineage'):
        digest.update(name.encode())
        digest.update(tree_hash(root / name).encode())
    return digest.hexdigest()


def record(path, value):
    write_json(path, dict(value, updated_utc=datetime.now(timezone.utc).isoformat()))


def check_identity(experiment):
    experiment = Path(experiment).resolve()
    plan = json.loads((experiment / 'plan.json').read_text())
    if code_hash() != plan['source_sha256'] or file_hash(plan['manifest']) != plan['manifest_sha256']:
        raise ValueError('Frozen source or manifest changed')
    for task in plan['tasks']:
        if file_hash(experiment / 'configs' / (task['name'] + '.json')) != task['config_sha256']:
            raise ValueError('Declared training configuration changed: ' + task['name'])
    return plan
