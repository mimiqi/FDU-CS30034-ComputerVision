"""Create an auditable recovery run, preserving every checkpoint state tensor."""
import argparse
import csv
from datetime import datetime, timezone
import gc
import hashlib
import json
from pathlib import Path
import shutil

import torch


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def equivalent(a, b):
    if isinstance(a, torch.Tensor):
        assert torch.equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            equivalent(a[key], b[key])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            equivalent(x, y)
    else:
        assert a == b


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent-experiment', type=Path, required=True)
    parser.add_argument('--recovery-experiment', type=Path, required=True)
    args = parser.parse_args()
    parent, recovery = args.parent_experiment, args.recovery_experiment
    old_plan, new_plan = [json.loads((p / 'plan.json').read_text()) for p in (parent, recovery)]
    before, after = [p['model_sources']['resshift'] for p in (old_plan, new_plan)]
    old_source, new_source = parent / before['directory'], recovery / after['directory']
    old_files = {f.relative_to(old_source) for f in old_source.rglob('*.py')}
    new_files = {f.relative_to(new_source) for f in new_source.rglob('*.py')}
    assert old_files == new_files
    changed = [str(f) for f in sorted(old_files) if (old_source / f).read_bytes() != (new_source / f).read_bytes()]
    assert changed == ['families/train.py']
    origin, destination = parent / 'runs/resshift', recovery / 'runs/resshift'
    if destination.exists():
        raise FileExistsError(destination)
    checkpoints = destination / 'checkpoints'
    checkpoints.mkdir(parents=True, mode=0o2770)
    destination.chmod(0o2770)
    record = dict(status='complete', created_utc=datetime.now(timezone.utc).isoformat(),
        origin_run=str(origin), resume_step=2000, failed_step=2308,
        origin_family_source_sha256=before['sha256'], runtime_family_source_sha256=after['sha256'],
        changed_python_files=changed, checkpoints={},
        policy='Only source-compatibility metadata changes. Model, optimizer, EMA, GradScaler and RNG states remain exactly equal. The failed tail is retained in the parent run.')
    for filename in ('config.json', 'initialization.json'):
        shutil.copyfile(origin / filename, destination / filename)
    environment = json.loads((origin / 'environment.json').read_text())
    environment.update(family_source_sha256=after['sha256'], recovery=record['policy'],
        origin_family_source_sha256=before['sha256'])
    (destination / 'environment.json').write_text(json.dumps(environment, indent=2) + '\n')
    for filename in ('train.csv', 'validation.csv'):
        with (origin / filename).open(newline='') as stream:
            reader = csv.DictReader(stream)
            header, rows = reader.fieldnames, [r for r in reader if int(r['step']) <= 2000]
        with (destination / filename).open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=header)
            writer.writeheader()
            writer.writerows(rows)
    for filename in ('initial.pt', 'best.pt', 'last.pt'):
        src, dst = origin / 'checkpoints' / filename, checkpoints / filename
        state = torch.load(src, map_location='cpu', weights_only=True)
        assert state['family_source_sha256'] == before['sha256']
        assert state['step'] == (0 if filename == 'initial.pt' else 2000)
        lineage = dict(origin_checkpoint_path=str(src), origin_checkpoint_sha256=sha(src),
            origin_family_source_sha256=before['sha256'], runtime_family_source_sha256=after['sha256'],
            original_step=state['step'], changed_python_files=changed, policy=record['policy'])
        migrated = dict(state, family_source_sha256=after['sha256'], recovery=lineage)
        temporary = dst.with_suffix('.pt.tmp')
        torch.save(migrated, temporary)
        temporary.replace(dst)
        reloaded = torch.load(dst, map_location='cpu', weights_only=True)
        for key in state:
            if key != 'family_source_sha256':
                equivalent(state[key], reloaded[key])
        record['checkpoints'][filename] = dict(**lineage, migrated_sha256=sha(dst),
            all_state_tensors_and_non_source_fields_exactly_equal=True)
        print('Verified unchanged checkpoint state:', filename, flush=True)
        del state, migrated, reloaded
        gc.collect()
    (destination / 'recovery.json').write_text(json.dumps(record, indent=2) + '\n')
    for path in destination.rglob('*'):
        path.chmod(0o2770 if path.is_dir() else 0o660)
    print('Recovery run prepared:', destination, flush=True)


if __name__ == '__main__':
    main()
