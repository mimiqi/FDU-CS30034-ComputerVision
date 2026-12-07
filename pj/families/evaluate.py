"""Evaluate sampled x2 predictions with RGB float metrics and LPIPS."""
import argparse
import csv
import json
from pathlib import Path

import torch

from sr.data import PairedImages
from sr.evaluate import save_image
from sr.metrics import metric_description
from sr.utils import file_hash, seed_everything, write_json
from .runtime import build, evaluate, family_environment, source_hash


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--pretrained', type=Path, required=True)
    parser.add_argument('--split', choices=['val', 'test'], required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--save-images', action='store_true')
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    seed_everything(0)
    device = torch.device('cuda')
    state = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    assert state['family_source_sha256'] == source_hash()
    pairs = PairedImages(args.manifest, args.split)
    assert pairs.manifest_sha256 == state['manifest_sha256']
    config = state['config']
    model = build(config, args.pretrained).to(device)
    model.load_train_state(state['model'])
    import lpips
    perceptual = lpips.LPIPS(net='alex').to(device).eval().requires_grad_(False)
    args.output.mkdir(parents=True)
    callback = (lambda identity, tensor: save_image(args.output / 'images' / (identity + '.png'), tensor)) if args.save_images else None
    scores, summary = evaluate(model, pairs, device, config, args.seed, callback, perceptual)
    with (args.output / 'per_image.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(scores[0]))
        writer.writeheader()
        writer.writerows(scores)
    write_json(args.output / 'summary.json', dict(status='measured', method=config['family'], split=args.split,
        **summary, checkpoint_step=state['step'], checkpoint_sha256=file_hash(args.checkpoint),
        manifest_sha256=pairs.manifest_sha256, family_source_sha256=source_hash(),
        config=config, initialization=state['initialization'], selection=state['selection'],
        parameters=state['parameters'], total_parameters=state['total_parameters'],
        protocol=metric_description(config['evaluation']), environment=family_environment(device, config),
        inference=dict(mode='full-image', self_ensemble=False, sampling=config['sampling'],
                       lpips='alex, RGB float, clamp predictions to[0,1], convert to[-1,1], no crop or resize',
                       timing='Full pipeline forward including native padding, diffusion steps and frozen autoencoder; excludes metrics and PNG saving.')))


if __name__ == '__main__':
    main()
