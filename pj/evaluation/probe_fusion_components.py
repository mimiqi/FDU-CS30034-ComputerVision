"""Decompose selected fusion corrections on two fixed validation crops."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

import torch
from torch.nn import functional as F


def main(experiment):
    os.umask(0o007)
    plan = json.loads((experiment / 'plan.json').read_text())
    parent = Path(plan['parent_experiment'])
    sys.path.insert(0, str(parent / 'source'))
    from sr.data import PairedImages
    from sr.utils import file_hash
    from sr_refine.common import check_identity
    from sr_refine.models import build
    original = check_identity(parent)
    pairs = PairedImages(original['manifest'], 'val', original['data_root'], verify_hashes=False)
    inputs = []
    for sample_id in [original['visualization_ids']['val'][i] for i in (0, 2)]:
        index = next(i for i, r in enumerate(pairs.samples) if r['id'] == sample_id)
        lr, _, _ = pairs[index]
        assert file_hash(pairs.root / pairs.samples[index]['lr']) == pairs.samples[index]['lr_sha256']
        size = min(256, *lr.shape[-2:]); top, left = (lr.shape[-2] - size) // 2, (lr.shape[-1] - size) // 2
        inputs.append((sample_id, lr[None, :, top:top + size, left:left + size]))
    rows = []
    def rms(x):
        return float(x.square().mean().sqrt())
    with torch.inference_mode():
        for seed in (42, 7, 2026):
            checkpoint = plan['checkpoints'][str(seed)]
            assert file_hash(checkpoint['path']) == checkpoint['sha256']
            state = torch.load(checkpoint['path'], map_location='cpu', weights_only=True)
            model = build(state['config']['model'], 'spatial').eval()
            model.load_state_dict(state['model'], strict=True)
            for sample_id, crop in inputs:
                handles = []
                for position, fusion in model.fusions.items():
                    def capture(module, args, result, position=position):
                        x = args[0]; z = module.reduce(x)
                        local, context = module.local(z), module.context(z)
                        weights = module.gate(torch.cat((local, context), dim=1)).softmax(1)
                        mixed = weights[:, :1] * local + weights[:, 1:] * context
                        correction = result - x
                        centered = correction - correction.mean((-2, -1), keepdim=True)
                        content = F.conv2d(mixed, module.project.weight, bias=None)
                        branch_difference = F.conv2d(local - context, module.project.weight, bias=None)
                        rows.append(dict(seed=seed, id=sample_id, layer=position,
                            correction_rms=rms(correction), correction_centered_energy_fraction=(rms(centered) / rms(correction)) ** 2,
                            project_bias_rms=rms(module.project.bias), projected_features_rms=rms(content),
                            projected_branch_difference_rms=rms(branch_difference),
                            branch_difference_to_correction_rms=rms(branch_difference) / rms(correction)))
                    handles.append(fusion.register_forward_hook(capture))
                model(crop)
                for handle in handles: handle.remove()
    output = experiment / 'reports/component_probe.csv'
    with output.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    result = dict(rows=rows, script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        source_sha256=original['source_sha256'], scope='Two predeclared validation256x256LRcenter crops; not full-image metric results.',
        note='Bias and feature RMS are not additive energy fractions; the centered correction fraction removes the full per-channel spatial mean.')
    (experiment / 'reports/component_probe.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(rows, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', type=Path, required=True)
    torch.set_num_threads(2)
    main(parser.parse_args().experiment.resolve())
