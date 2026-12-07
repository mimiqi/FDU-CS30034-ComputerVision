"""Finish report publication without altering frozen training source or weights."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(experiment):
    os.umask(0o007)
    experiment = Path(experiment).resolve()
    project = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(experiment / 'source'))
    # Identity checks resolve against the original frozen package. The updated
    # publication-only module has its own explicit fingerprint below.
    from sr_refine.common import check_identity, record
    plan = check_identity(experiment)
    for task in plan['tasks']:
        status = json.loads((experiment / 'status' / (task['name'] + '.json')).read_text())
        complete = json.loads((experiment / 'runs' / task['name'] / 'training_complete.json').read_text())
        if status['status'] != 'complete' or complete['status'] != 'complete' or complete['step'] != 10000:
            raise ValueError('Training and evaluation must already be complete')
    lane_path = experiment / 'status/lane_1.json'
    original = json.loads(lane_path.read_text())
    archive = experiment / 'probes/publication_failure_lane1_original.json'
    if original['status'] == 'failed':
        if 'shutil.py' not in original.get('traceback', '') or 'PermissionError' not in original['traceback']:
            raise ValueError('Unexpected failure; do not reclassify it as publication-only')
        if not archive.exists():
            archive.write_bytes(lane_path.read_bytes())
    reporter = project / 'sr_refine/report.py'
    spec = importlib.util.spec_from_file_location('sr_refine.recovery_report', reporter)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.publish(experiment)
    publisher = json.loads((experiment / 'reports/publisher.json').read_text())
    if publisher['status'] != 'complete':
        raise ValueError('Publication did not finish')
    destination = Path(publisher['published'])
    for name in ('comparison.csv', 'paired_deltas.csv', 'seed_statistics.csv', 'analysis.json',
                 'training_curves.png', 'inference_window_selection.json'):
        if sha(experiment / 'reports' / name) != sha(destination / name):
            raise ValueError('Published content differs from original report')
    if sha(experiment / 'plan.json') != sha(destination / 'plan.json'):
        raise ValueError('Published plan differs')
    record(experiment / 'probes/publication_recovery.json', dict(status='complete',
        frozen_training_source_sha256=plan['source_sha256'],
        publication_script_sha256=sha(__file__), reporter_sha256=sha(reporter),
        reason='Cross-account copy2 attempted to set timestamps on an existing file owned by another project account.',
        repair='Atomic content-only publication; frozen training package and weights unchanged.',
        original_failure=str(archive), published=str(destination)))
    if original['status'] == 'failed':
        record(lane_path, {key: value for key, value in dict(original, status='complete',
            publication_recovery=str(experiment / 'probes/publication_recovery.json')).items() if key != 'traceback'})
    print(json.dumps(publisher, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', type=Path, required=True)
    args = parser.parse_args()
    main(args.experiment)
