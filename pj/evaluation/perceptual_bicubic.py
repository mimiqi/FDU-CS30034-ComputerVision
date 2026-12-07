"""Add a CPU, float-image LPIPS reference without taking a training GPU."""
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path('/inspurfs/group/mayuexin/chenlx/CGproj')
EXP = ROOT / 'outputs/xiangfeng/realsr_v3_x2_families_20261202'
OUTPUT = ROOT / 'FDU-CS30034-ComputerVision/pj/evaluation/reported/realsr_v3_x2_families_20261202/bicubic_lpips'
PLAN = json.loads((EXP / 'plan.json').read_text())
sys.path.insert(0, str(EXP / PLAN['model_sources']['resshift']['directory']))

import lpips
import torch
from sr.data import PairedImages
from sr.engine import bicubic
from sr.metrics import metric_description
from sr.utils import environment, seed_everything, write_json
from families.runtime import evaluate, source_hash


class Bicubic(torch.nn.Module):
    def forward(self, image):
        return bicubic(image)


def main():
    os.umask(0o007)
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    assert source_hash() == PLAN['model_sources']['resshift']['sha256']
    assert hashlib.sha256(Path(PLAN['manifest']).read_bytes()).hexdigest() == PLAN['manifest_sha256']
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    OUTPUT.mkdir()
    seed_everything(0)
    device = torch.device('cpu')
    config = json.loads((EXP / 'configs/resshift.json').read_text())
    perceptual = lpips.LPIPS(net='alex').eval().requires_grad_(False)
    for split in ('val', 'test'):
        pairs = PairedImages(Path(PLAN['manifest']), split)
        scores, summary = evaluate(Bicubic(), pairs, device, config, seed=0, perceptual=perceptual)
        historical = ROOT / 'outputs/zhongym2024/realsr_v3_x2_20261202/evaluations' / ('bicubic_val' if split == 'val' else 'bicubic')
        with (historical / 'per_image.csv').open(newline='') as stream:
            old = {r['id']: r for r in csv.DictReader(stream)}
        differences = {metric: max(abs(float(old[r['id']][metric]) - r[metric]) for r in scores)
                       for metric in ('psnr_rgb_db', 'ssim_rgb')}
        assert differences['psnr_rgb_db'] < 1e-5 and differences['ssim_rgb'] < 1e-6
        folder = OUTPUT / split
        folder.mkdir()
        with (folder / 'per_image.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(scores[0]))
            writer.writeheader()
            writer.writerows(scores)
        write_json(folder / 'summary.json', dict(status='measured', method='bicubic', split=split,
            **summary, parameters=0, manifest_sha256=PLAN['manifest_sha256'],
            protocol=metric_description(config['evaluation']), environment=environment(device),
            lpips=dict(network='alex', version='0.1.4', rgb_range=[-1, 1], prediction_clamp=[0, 1],
                       quantized=False, resize=False, extra_crop=0),
            historical_rgb_max_abs_differences=differences,
            note='CPU timing is not comparable to GPU model timing. Deterministic Bicubic needs no repeated sampling seeds.'))
    write_json(OUTPUT / 'audit.json', dict(status='complete', manifest_sha256=PLAN['manifest_sha256'],
        family_runtime_sha256=source_hash(), script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))


if __name__ == '__main__':
    main()
