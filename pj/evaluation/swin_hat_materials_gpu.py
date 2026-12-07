"""Fixed-weight material generation; imports only the immutable experiment model.

No optimizer, training updates, tiling, test-based choice, or holder management.
Each worker acquires the existing per-UUID project lease and verifies allocation.
"""
import argparse
import csv
from datetime import datetime
import fcntl
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import statistics
import sys
import time
import traceback

os.umask(0o007)
ROOT = Path('/inspurfs/group/mayuexin/chenlx/CGproj')
E = ROOT / 'outputs/zhongym2024/realsr_v3_x2_swin_hat_20261205'
M = E / 'materials_20261207'
sys.path.insert(0, str(E / 'source'))
import numpy as np
import torch
from PIL import Image
from scipy.ndimage import sobel
from sr.data import PairedImages, read_rgb
from sr.engine import bicubic
from sr.metrics import rgb_metrics
from sr.utils import environment, file_hash, seed_everything, write_json
from sr_lineage.common import check_identity
from sr_lineage.models import build, state_hash


def read(path):
    return json.loads(Path(path).read_text())


def rows(path):
    with Path(path).open() as f:
        return list(csv.DictReader(f))


def table(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]))
        w.writeheader(); w.writerows(data)
    tmp.replace(path)


def gradient(x):
    gray = x @ np.array([.299, .587, .114], dtype=np.float32)
    return np.stack([sobel(gray, axis=i, mode='reflect') / 8 for i in (0, 1)], axis=-1)


def crop_xy(target):
    h, w = target.shape[:2]
    side = 128
    gray = target.astype(np.float32).mean(2)
    coords = [(x, y) for y in range(0, h-side+1, side) for x in range(0, w-side+1, side)]
    def activity(p):
        x, y = p; a = gray[y:y+side, x:x+side]
        return np.abs(np.diff(a, axis=0)).mean()+np.abs(np.diff(a, axis=1)).mean()
    return max(coords, key=activity)


def case_arrays(name, split, sample_id, prediction, target):
    folder = M / 'cases' / split / name
    folder.mkdir(parents=True, exist_ok=True)
    sr = prediction.permute(1, 2, 0).numpy()
    hr = target.permute(1, 2, 0).numpy()
    # Match the declared crop selector's uint8 HR arithmetic exactly.
    x, y = crop_xy(np.rint(hr * 255).astype(np.uint8))
    mse = np.square(sr.astype(np.float64)-hr).mean(2)
    h, w = mse.shape; scale = min(1., 512/max(h,w))
    small = torch.nn.functional.interpolate(torch.from_numpy(mse.astype(np.float32))[None,None],
        size=(max(1, round(h*scale)), max(1, round(w*scale))), mode='area')[0,0].numpy()
    np.savez_compressed(folder / (Path(sample_id).name + '.npz'),
        crop_xy=np.array([x,y]), crop_sr=sr[y:y+128,x:x+128],
        crop_mse=mse[y:y+128,x:x+128].astype(np.float32), mse_small=small)


def load(task, plan):
    path = E / 'runs' / task['name'] / 'checkpoints/best.pt'
    digest = file_hash(path)
    reference = read(E/'evaluations/val'/task['name']/'summary.json')
    if digest != reference['checkpoint_sha256']:
        raise ValueError('Selected checkpoint changed')
    state = torch.load(path, map_location='cpu', weights_only=True)
    if (state['source_sha256'] != plan['source_sha256'] or state['parent'] != task['parent']
            or state['manifest_sha256'] != plan['manifest_sha256']):
        raise ValueError('Checkpoint provenance changed')
    model = build(state['config']['model'], state['variant'])
    model.load_state_dict(state['model'], strict=True)
    before = state_hash(model)
    model = model.cuda().eval()
    return model, state, path, digest, before


def regional(seed, plan, material):
    pairs = PairedImages(plan['manifest'], 'val', plan['data_root'])
    masks = {r['id']:r for r in read(material['mask_manifest'])['masks']}
    assert set(masks) == {r['id'] for r in pairs.samples}
    for entry in masks.values():
        if file_hash(entry['path']) != entry['sha256']:
            raise ValueError('HR regional masks changed')
    tasks = [t for t in plan['tasks'] if t['seed'] == seed]
    for task in tasks:
        name = task['name']; dest = M/'regional'/name
        if (dest/'summary.json').exists():
            done = read(dest/'summary.json')
            assert done['status']=='complete' and done['material_plan_sha256']==file_hash(M/'plan.json')
            continue
        model, state, checkpoint, digest, before = load(task, plan)
        protocol = state['config']['evaluation']
        expected = {r['id']:r for r in rows(E/'evaluations/val'/name/'per_image.csv')}
        data, measured = [], []
        max_delta = dict(psnr_rgb_db=0.,ssim_rgb=0.)
        with torch.inference_mode():
            for index in range(len(pairs)):
                lr, hr, sample_id = pairs[index]
                prediction = model(lr[None].cuda())[0].float().cpu().clamp(0,1)
                scores = rgb_metrics(prediction, hr, protocol)
                for k, tol in material['metric_tolerances'].items():
                    diff = abs(scores[k]-float(expected[sample_id][k]));max_delta[k]=max(max_delta[k],diff)
                    if diff > tol:
                        raise ValueError(f'{name} {sample_id} {k}: delta {diff} > {tol}')
                measured.append(dict(id=sample_id,camera=pairs.samples[index]['camera'],**scores))
                sr = prediction.permute(1,2,0).numpy(); target=hr.permute(1,2,0).numpy()
                label = np.array(Image.open(masks[sample_id]['path']))
                error = np.square(sr.astype(np.float64)-target).mean(2)
                hg, pg = gradient(target), gradient(sr)
                for region_id, region in enumerate(material['regions']):
                    mask = label == region_id; count=int(mask.sum())
                    if not count:raise ValueError('Empty declared region')
                    h2=np.square(hg[mask],dtype=np.float64).sum();p2=np.square(pg[mask],dtype=np.float64).sum()
                    data.append(dict(name=name,condition=task['condition'],seed=seed,id=sample_id,
                        camera=pairs.samples[index]['camera'],region=region,pixels=count,
                        sse=float(error[mask].sum()),mse=float(error[mask].mean()),
                        gradient_energy_ratio=float(p2/max(h2,1e-20)),
                        gradient_cosine=float((hg[mask]*pg[mask]).sum(dtype=np.float64)/max(np.sqrt(h2*p2),1e-20))))
                if seed==42 and sample_id in plan['figure_ids']['val']:
                    case_arrays(name,'val',sample_id,prediction,hr)
                table(dest/'per_image.csv',measured);table(dest/'regions.csv',data)
                write_json(M/'status'/f'seed{seed}.json',dict(status='running',name=name,images=index+1,total=41,pid=os.getpid()))
                print(f'{name} {index+1}/41 verified',flush=True)
                del prediction, sr, target, error, hg, pg
            if seed==42:
                samples={s['id']:s for s in read(plan['manifest'])['samples']}
                test_rows=[]
                expected_test={r['id']:r for r in rows(E/'evaluations/test'/name/'per_image.csv')}
                for sample_id in plan['figure_ids']['test']:
                    sample=samples[sample_id]
                    for kind in ['lr','hr']:
                        if file_hash(Path(plan['data_root'])/sample[kind])!=sample[kind+'_sha256']:
                            raise ValueError('Fixed test input changed')
                    lr=read_rgb(Path(plan['data_root'])/sample['lr']);hr=read_rgb(Path(plan['data_root'])/sample['hr'])
                    prediction=model(lr[None].cuda())[0].float().cpu().clamp(0,1)
                    scores=rgb_metrics(prediction,hr,protocol)
                    for k,tol in material['metric_tolerances'].items():
                        if abs(scores[k]-float(expected_test[sample_id][k]))>tol:raise ValueError('Fixed test case score changed')
                    case_arrays(name,'test',sample_id,prediction,hr)
                    test_rows.append(dict(id=sample_id,**scores));del prediction
                table(dest/'fixed_test_cases.csv',test_rows)
        model.cpu()
        if state_hash(model)!=before or file_hash(checkpoint)!=digest:raise ValueError('Weights changed during diagnostics')
        write_json(dest/'summary.json',dict(status='complete',name=name,seed=seed,images=41,rows=len(data),
            source_sha256=plan['source_sha256'],manifest_sha256=plan['manifest_sha256'],
            checkpoint_sha256=digest,selected_step=state['step'],unchanged_model_sha256=before,
            material_plan_sha256=file_hash(M/'plan.json'),max_metric_delta=max_delta,
            float_diagnostics=True,training_updates=0))
        del model,state;gc.collect();torch.cuda.empty_cache()
    write_json(M/'status'/f'seed{seed}.json',dict(status='complete',seed=seed,cells=5,images=205,training_updates=0))


def benchmark(plan, material):
    values=[]
    for task in [t for t in plan['tasks'] if t['seed']==42]:
        model,state,checkpoint,digest,before=load(task,plan)
        for size in material['benchmark']['sizes']:
            torch.manual_seed(42);value=torch.rand(1,3,size,size,device='cuda')
            with torch.inference_mode():
                for _ in range(5):model(value)
                torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
                times=[]
                for _ in range(20):
                    torch.cuda.synchronize();start=time.perf_counter();prediction=model(value)
                    torch.cuda.synchronize();times.append((time.perf_counter()-start)*1000)
                    del prediction
                peak=torch.cuda.max_memory_allocated()/1024**2
            values.append(dict(condition=task['condition'],seed=42,size=size,parameters=sum(v.numel() for v in model.parameters()),
                checkpoint_sha256=digest,selected_step=state['step'],median_ms=statistics.median(times),
                mean_ms=statistics.mean(times),p10_ms=float(np.quantile(times,.1)),p90_ms=float(np.quantile(times,.9)),
                peak_allocated_mib=peak,raw_ms=times))
            write_json(M/'benchmark.json',dict(status='running',rows=values,protocol=material['benchmark']))
            print('benchmark',task['name'],size,values[-1]['median_ms'],flush=True)
            del value;torch.cuda.empty_cache()
        model.cpu()
        assert state_hash(model)==before and file_hash(checkpoint)==digest
        del model,state;gc.collect();torch.cuda.empty_cache()
    write_json(M/'benchmark.json',dict(status='complete',rows=values,protocol=material['benchmark'],
        material_plan_sha256=file_hash(M/'plan.json'),environment=environment(torch.device('cuda')),
        cuda_visible_devices=os.environ['CUDA_VISIBLE_DEVICES'],training_updates=0))


def main(role):
    material=read(M/'plan.json')
    if file_hash(__file__)!=material['gpu_script_sha256']:raise ValueError('Frozen material worker changed')
    if file_hash(material['mask_manifest'])!=material['mask_manifest_sha256']:raise ValueError('Mask manifest changed')
    plan=check_identity(E);lane=material['roles'][role]
    if os.environ.get('CUDA_VISIBLE_DEVICES')!=lane['gpu']:raise ValueError('Wrong explicit CUDA device')
    spec=importlib.util.spec_from_file_location('allocated_hpc',E/'controllers/swin_hat_hpc.py')
    hpc=importlib.util.module_from_spec(spec);spec.loader.exec_module(hpc)
    lease=hpc.LEASES/('gpu_'+lane['gpu']+'.lock')
    with lease.open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        checked=hpc.preflight(lane)
        write_json(M/'gpu_audits'/(role+'.json'),checked)
        seed_everything(0);torch.set_num_threads(2)
        if role=='benchmark':benchmark(plan,material)
        else:regional(int(role[4:]),plan,material)
    write_json(M/'status'/(role+'.json'),dict(status='complete',pid=os.getpid(),training_updates=0))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--role',required=True,choices=['seed42','seed7','seed2026','benchmark'])
    args=parser.parse_args()
    try:main(args.role)
    except BaseException:
        write_json(M/'status'/(args.role+'.json'),dict(status='failed',pid=os.getpid(),traceback=traceback.format_exc()))
        raise
