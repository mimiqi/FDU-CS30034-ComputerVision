"""Validate real full-size GPU training and largest-image inference before a run."""
import argparse
import gc
import json
from pathlib import Path
import sys
import time
import os
import socket


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--manifest', required=True, type=Path)
    parser.add_argument('--pretrained', required=True, type=Path)
    parser.add_argument('--variant', required=True)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    plan_path = args.output.parent.parent / 'plan.json'
    if plan_path.exists():
        model_source = json.loads(plan_path.read_text()).get('model_sources', {}).get(args.variant)
        if model_source:
            args.source = plan_path.parent / model_source['directory']
    sys.path.insert(0, str(args.source))
    import torch
    from sr.data import read_rgb
    from sr.model import build_model, load_pretrained, parameter_count
    from sr.utils import file_hash, seed_everything, source_hash, write_json

    cfg = json.loads(args.config.read_text())
    if args.output.exists():
        previous = json.loads(args.output.read_text())
        assert previous['status'] == 'passed'
        assert previous['source_sha256'] == source_hash()
        assert previous['config_sha256'] == file_hash(args.config)
        assert previous['initialization']['sha256'] == file_hash(args.pretrained)
        print('Identical probe already passed; avoiding a duplicate GPU workload.', flush=True)
        return
    seed_everything(cfg['training']['seed'])
    model = build_model(cfg['model'], args.variant)
    initialization = load_pretrained(model, args.pretrained)
    model = model.cuda().train()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg['training']['learning_rate'])
    size, batch = cfg['training']['patch_size'], cfg['training']['batch_size']
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    for step in range(2):
        lr = torch.rand(batch, 3, size, size, device='cuda')
        hr = torch.rand(batch, 3, size * 2, size * 2, device='cuda')
        optimizer.zero_grad(set_to_none=True)
        prediction = model(lr)
        loss = torch.nn.functional.l1_loss(prediction, hr)
        assert torch.isfinite(loss)
        loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        optimizer.step()
        torch.cuda.synchronize()
        print('training probe step', step + 1, 'loss', loss.item(), flush=True)
    training_seconds = (time.perf_counter() - start) / 2
    training_peak = torch.cuda.max_memory_allocated() / 1024 ** 2
    del optimizer, prediction, loss, lr, hr
    model.zero_grad(set_to_none=True)
    gc.collect()
    torch.cuda.empty_cache()
    manifest = json.loads(args.manifest.read_text())
    row = max((r for r in manifest['samples'] if r['split'] == 'val'),
              key=lambda r: r['lr_size'][0] * r['lr_size'][1])
    lr = read_rgb(Path(manifest['data_root']) / row['lr']).unsqueeze(0).cuda()
    torch.cuda.reset_peak_memory_stats()
    model.eval()
    start = time.perf_counter()
    with torch.inference_mode():
        prediction = model(lr)
        torch.cuda.synchronize()
        assert list(prediction.shape[-2:][::-1]) == row['hr_size']
        assert torch.isfinite(prediction).all()
    result = dict(status='passed', variant=args.variant, source_sha256=source_hash(),
        config_sha256=file_hash(args.config),
        device_name=torch.cuda.get_device_name(), hostname=socket.gethostname(),
        cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
        slurm_job_id=os.environ.get('SLURM_JOB_ID'), torch_version=str(torch.__version__),
        initialization=initialization, parameters=parameter_count(model),
        train_probe=dict(batch_size=batch, lr_patch_size=size, steps=2,
                         seconds_per_step_with_first_use=training_seconds, peak_allocated_mib=training_peak),
        largest_validation_image=dict(id=row['id'], lr_size=row['lr_size'],
            seconds=time.perf_counter() - start, peak_allocated_mib=torch.cuda.max_memory_allocated() / 1024 ** 2),
        note='Probe weights were updated on random diagnostic tensors and are discarded. Formal training reloads the untouched official weights.')
    write_json(args.output, result)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
