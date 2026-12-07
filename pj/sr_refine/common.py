"""New experiment identity; original source/checkpoint identities stay explicit."""
import hashlib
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
    for name in ('sr', 'sr_refine'):
        digest.update(name.encode())
        digest.update(tree_hash(root / name).encode())
    return digest.hexdigest()


def record(path, value):
    write_json(path, {**value, 'updated_utc': datetime.now(timezone.utc).isoformat()})


def check_identity(experiment):
    import json
    experiment = Path(experiment)
    plan = json.loads((experiment / 'plan.json').read_text())
    if code_hash() != plan['source_sha256']:
        raise ValueError('Execution source differs from the frozen experiment identity')
    if file_hash(plan['manifest']) != plan['manifest_sha256']:
        raise ValueError('Manifest differs from the predeclared split')
    return plan
