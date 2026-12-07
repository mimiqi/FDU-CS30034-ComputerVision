"""Float RGB full-image evaluation of selected SwinIR/HAT lineage checkpoints."""
import argparse
import csv
import json
from pathlib import Path

import torch

from sr.data import PairedImages
from sr.engine import evaluate_pairs
from sr.evaluate import save_image
from sr.metrics import metric_description
from sr.model import parameter_count
from sr.utils import environment, file_hash, seed_everything, write_json
from .common import check_identity, code_hash
from .models import build


def evaluate(experiment, name, split, device_name='cuda'):
    experiment = Path(experiment)
    plan = check_identity(experiment)
    device = torch.device(device_name)
    seed_everything(0)
    task = next((t for t in plan['tasks'] if t['name'] == name), None)
    if task:
        checkpoint = experiment / 'runs' / name / 'checkpoints/best.pt'
        state = torch.load(checkpoint, map_location='cpu', weights_only=True)
        if state['source_sha256'] != code_hash() or state['manifest_sha256'] != plan['manifest_sha256']:
            raise ValueError('Checkpoint provenance changed')
        cfg, variant = state['config'], state['variant']
        step, lineage = state['step'], state['parent']
    else:
        control = next(c for c in plan['controls'] if c['name'] == name)
        if split not in control['splits']:
            raise ValueError('This control was not predeclared for this split')
        lineage = plan['parents'][control['family']]
        checkpoint = Path(lineage['path'])
        if file_hash(checkpoint) != lineage['sha256']:
            raise ValueError('Parent checkpoint changed')
        state = torch.load(checkpoint, map_location='cpu', weights_only=True)
        cfg = json.loads(json.dumps(state['config']))
        variant, step = state['variant'], 0
        if control.get('window'):
            cfg['model'].update(cca_scope='local', cca_window=control['window'])
            cfg['model']['cca_blocks'] = control.get('blocks', [6])
    model = build(cfg['model'], variant)
    model.load_state_dict(state['model'], strict=True)
    model = model.to(device).eval()
    pairs = PairedImages(plan['manifest'], split, plan['data_root'])
    output = experiment / 'evaluations' / split / name
    if (output / 'summary.json').exists():
        summary = json.loads((output / 'summary.json').read_text())
        if (summary['checkpoint_sha256'] != file_hash(checkpoint) or
                summary['source_sha256'] != code_hash()):
            raise ValueError('Existing evaluation identity differs')
        return summary
    output.mkdir(parents=True, exist_ok=True)
    selected = set(plan['visualization_ids'][split])

    def save(sample_id, sr):
        if sample_id in selected:
            save_image(output / 'images' / (sample_id + '.png'), sr)

    rows, scores = evaluate_pairs(model, pairs, device, cfg['evaluation'],
                                 warmup=0, repeats=1, save_callback=save)
    with (output / 'per_image.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = dict(status='measured', method=name, split=split, **scores,
        source_sha256=code_hash(), manifest_sha256=plan['manifest_sha256'],
        checkpoint_sha256=file_hash(checkpoint), checkpoint_step=step,
        parameters=parameter_count(model), parent=lineage, config=cfg,
        protocol=metric_description(cfg['evaluation']), environment=environment(device),
        inference=dict(mode='full-image', tiling=False, self_ensemble=False,
                       timing='one forward/image, no warmup; diagnostic timing only'),
        visualization_ids=sorted(selected), png_role='display only; metrics computed before uint8 conversion')
    write_json(output / 'summary.json', summary)
    print(name, split, scores, flush=True)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', type=Path, required=True)
    parser.add_argument('--name', required=True)
    parser.add_argument('--split', choices=('val', 'test'), required=True)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    evaluate(args.experiment, args.name, args.split, args.device)
