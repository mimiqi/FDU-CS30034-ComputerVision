"""Add distributed provenance checks to the existing result publication audits."""
import argparse
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys

ROOT = Path('/inspurfs/group/mayuexin/chenlx/CGproj')
PJ = ROOT / 'FDU-CS30034-ComputerVision/pj'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def audit_parallel(experiment, variant):
    import torch
    plan = read(experiment / 'plan.json')
    run = experiment / 'runs' / variant
    execution = read(run / 'parallel_execution.json')
    digest = hashlib.sha256()
    for file in sorted((experiment / plan['parallel_source'] / 'sr_parallel').glob('*.py')):
        digest.update(file.name.encode())
        digest.update(file.read_bytes())
    assert digest.hexdigest() == execution['source_sha256'] == plan['parallel_source_sha256']
    assert execution['world_size'] == len(plan['tasks'][variant]['parallel_lane']['gpus']) == 2
    assert execution['global_batch'] == 8 and execution['local_batch'] == 4
    protocol = read(experiment / 'probes/collective_amp.json')
    assert protocol['status'] == 'passed' and protocol['parallel_source_sha256'] == digest.hexdigest()
    assert protocol['rng_replay'] and protocol['optimizer_steps'] == 1
    for world in (1, 2, 4):
        probe = read(experiment / 'probes' / f'{variant}_w{world}.json')
        assert probe['status'] == 'passed' and probe['global_batch'] == 8
        assert probe['core_source_sha256'] == plan['tasks'][variant]['core_sha256']
        assert probe['update_module_sha256'] == sha(experiment / plan['parallel_source'] / 'sr_parallel/common.py')
    migration = read(run / 'migration.json')
    assert migration['checkpoint_all_parent_values_equal']
    assert sha(Path(migration['parent_checkpoint'])) == migration['parent_checkpoint_sha256']
    assert read(run / 'resume_validation.json')['status'] == 'passed'
    assert read(experiment / 'status' / (variant + '_parent_retired.json'))['status'] == 'migrated'
    with (run / 'train.csv').open(newline='') as stream:
        steps = [int(row['step']) for row in csv.DictReader(stream)]
    assert steps == sorted(set(steps)) and steps[-1] == 20000
    state = torch.load(run / 'checkpoints/last.pt', map_location='cpu', weights_only=True)
    assert state['step'] == 20000 and state['parallel_execution'] == execution
    assert state['migration']['parallel_source_sha256'] == digest.hexdigest()


def copy_parallel_records(experiment, variant, destination):
    destination.mkdir(parents=True, exist_ok=True)
    run = experiment / 'runs' / variant
    for name in ('migration.json', 'parallel_execution.json', 'resume_validation.json'):
        shutil.copyfile(run / name, destination / name)
    for name in ('collective_amp.json', *[f'{variant}_w{world}.json' for world in (1, 2, 4)]):
        shutil.copyfile(experiment / 'probes' / name, destination / name)
    shutil.copyfile(experiment / 'status' / (variant + '_parent_retired.json'), destination / 'parent_retired.json')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', type=Path, required=True)
    parser.add_argument('--group', choices=['families', 'large'], required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--reporting-scripts', type=Path,
                        help='Frozen publication scripts and their fingerprints')
    args = parser.parse_args()
    os.umask(0o007)
    experiment = args.experiment.resolve()
    view = experiment / (args.group + '_view')
    scripts = (args.reporting_scripts or experiment / 'reporting_scripts').resolve()
    publisher = scripts / ('publish_family_backbones.py' if args.group == 'families' else 'publish_large_backbones.py')
    fingerprints = read(scripts / 'fingerprints.json')
    for name, digest in fingerprints.items():
        assert sha(scripts / name) == digest
    spec = importlib.util.spec_from_file_location('legacy_publication_audit', publisher)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.EXP = view
    module.PJ, module.ROOT = PJ, ROOT
    # These globals were derived when the relocated legacy module was imported.
    module.ORIGINAL = ROOT / 'outputs/xiangfeng/realsr_v3_x2_20261202'
    module.CPU = ROOT / 'outputs/zhongym2024/realsr_v3_x2_20261202'
    module.STATUS = view / 'status/report_publisher.json'
    original_audit, original_publish = module.audit, module.publish
    if args.group == 'families':
        def audited(family, plan):
            audit_parallel(experiment, family)
            return original_audit(family, plan)
        def publish(family, measured):
            result = original_publish(family, measured)
            copy_parallel_records(experiment, family, args.output / family / 'parallel_records')
            return result
        module.audit, module.publish = audited, publish
        sys.argv = [str(publisher), '--watch', '--experiment', str(view), '--output', str(args.output)]
    else:
        def audited(plan):
            for variant in ('hat_l', 'atd_v2'):
                audit_parallel(experiment, variant)
            return original_audit(plan)
        def publish(plan, runtime, output):
            result = original_publish(plan, runtime, output)
            for variant in ('hat_l', 'atd_v2'):
                copy_parallel_records(experiment, variant, result / 'records' / variant / 'parallel_records')
            return result
        module.audit, module.publish = audited, publish
        sys.argv = [str(publisher), '--watch', '--output', str(args.output)]
    module.main()


if __name__ == '__main__':
    main()
