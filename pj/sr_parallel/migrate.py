"""Copy an atomic parent checkpoint and prove all training state is retained."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import os
import shutil

import torch

from .common import activate, code_hash, read, write


def equal(left, right):
    if isinstance(left, torch.Tensor):
        assert left.dtype == right.dtype and left.shape == right.shape and torch.equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            equal(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right)
        for a, b in zip(left, right):
            equal(a, b)
    else:
        assert left == right, (left, right)


def csv_rows(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def prepare(experiment, variant):
    plan, spec, config = activate(experiment, variant)
    from sr.utils import atomic_save, file_hash
    parent = Path(spec['parent_run'])
    run = experiment / 'runs' / variant
    if (run / 'migration.json').exists():
        raise FileExistsError('Migration already prepared: ' + str(run))
    (run / 'checkpoints').mkdir(parents=True, exist_ok=True)
    original = experiment / 'checkpoints' / (variant + '_parent.pt')
    assert not original.exists()
    digest = hashlib.sha256()
    # Parent writers use rename, so this open file descriptor is a consistent
    # snapshot even if a newer validation checkpoint appears during the copy.
    with (parent / 'checkpoints/last.pt').open('rb') as source, original.open('xb') as target:
        while chunk := source.read(8 * 1024 * 1024):
            digest.update(chunk)
            target.write(chunk)
    state = torch.load(original, map_location='cpu', weights_only=True)
    assert state['config'] == config
    assert state['manifest_sha256'] == file_hash(Path(plan['manifest']))
    assert state.get('family_source_sha256', state.get('source_sha256')) == spec['core_sha256']
    validations = csv_rows(parent / 'validation.csv')
    selected = next(row for row in validations if int(row['step']) == state['step'])
    report = dict(status='prepared', created_utc=datetime.now(timezone.utc).isoformat(),
        parent_run=str(parent), parent_checkpoint=str(original), parent_checkpoint_sha256=digest.hexdigest(),
        parent_step=state['step'], parent_validation=selected,
        parent_best_step=state['best_step'], parent_core_sha256=spec['core_sha256'],
        parallel_source_sha256=code_hash(), preserved_fields=sorted(state),
        rng_policy=plan['rng_policy'], global_batch_preserved=config['training']['batch_size'],
        note='Old files are preserved. Unsaved updates after parent_step must be replayed; stochastic trajectories change at the world-size boundary.')
    # Metadata is the only added checkpoint field; every parent value is retained.
    state['migration'] = {key: value for key, value in report.items() if key != 'status'}
    atomic_save(state, run / 'checkpoints/last.pt')
    saved = torch.load(run / 'checkpoints/last.pt', map_location='cpu', weights_only=True)
    equal({key: value for key, value in saved.items() if key != 'migration'},
          {key: value for key, value in state.items() if key != 'migration'})
    del saved
    fields = ('format_version', 'variant', 'family', 'config', 'manifest_sha256', 'source_sha256',
        'family_source_sha256', 'parameters', 'total_parameters', 'initialization', 'pretrained', 'recovery', 'migration')
    metadata = {key: state[key] for key in fields if key in state}
    atomic_save(dict(**metadata, model=state['best_model'], step=state['best_step'],
        validation_psnr=state.get('best_score', state.get('best_psnr')),
        selection='EMA' if state.get('ema') is not None else 'online'), run / 'checkpoints/best.pt')
    shutil.copyfile(parent / 'checkpoints/initial.pt', run / 'checkpoints/initial.pt')
    write(run / 'config.json', config)
    write(run / 'initialization.json', state['initialization'])
    for name in ('environment.json', 'recovery.json'):
        if (parent / name).exists():
            shutil.copyfile(parent / name, run / ('parent_' + name))
    shutil.copyfile(Path(plan['manifest']), run / 'manifest.json')
    for name in ('train.csv', 'validation.csv', 'amp_overflow.csv'):
        if not (parent / name).exists():
            continue
        rows = csv_rows(parent / name)
        keep = [row for row in rows if int(row['step']) <= state['step']]
        if keep:
            with (run / name).open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(keep[0]))
                writer.writeheader()
                writer.writerows(keep)
    report['checkpoint_all_parent_values_equal'] = True
    write(run / 'migration.json', report)
    print('MIGRATION_PREPARED', variant, state['step'], 'best', state['best_step'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', type=Path, required=True)
    parser.add_argument('--variant', required=True)
    args = parser.parse_args()
    os.umask(0o007)
    prepare(args.experiment, args.variant)
