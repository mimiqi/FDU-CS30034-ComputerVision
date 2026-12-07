"""Real-batch backward, branch gradients, maximum-image VRAM and throughput checks."""
import argparse
import fcntl
import importlib.util
import json
from pathlib import Path
import statistics
import time

import torch

from sr.data import PairedImages, TrainingPatches
from sr.utils import file_hash,seed_everything,write_json
from .common import check_identity,code_hash
from .models import CONDITIONS,build,common_parameters_equal


def probe(experiment,lane_name):
    experiment=Path(experiment);plan=check_identity(experiment);lane=plan['lanes'][lane_name]
    controller=experiment/'controllers/swin_hat_hpc.py'
    if file_hash(controller)!=plan['controller_sha256']:raise RuntimeError('Controller changed')
    spec=importlib.util.spec_from_file_location('lineage_hpc',controller)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    import os
    if os.environ.get('CUDA_VISIBLE_DEVICES')!=lane['gpu']:raise RuntimeError('Wrong GPU restriction')
    with (module.LEASES/('gpu_'+lane['gpu']+'.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        write_json(experiment/'probes/gpu_preflight.json',module.preflight(lane))
        seed_everything(42);torch.set_num_threads(2)
        pairs=PairedImages(plan['manifest'],'train',plan['data_root'],cache_images=8)
        patches=TrainingPatches(pairs,64,8,42)
        batch=[patches[i] for i in range(8)]
        lr=torch.stack([p[0] for p in batch]).cuda();hr=torch.stack([p[1] for p in batch]).cuda()
        val=PairedImages(plan['manifest'],'val',plan['data_root'])
        maximum=max(range(len(val)),key=lambda i:val.samples[i]['lr_size'][0]*val.samples[i]['lr_size'][1])
        full_lr,_,max_id=val[maximum];full_lr=full_lr[None].cuda()
        parent_info=next(t['parent'] for t in plan['tasks'] if t['seed']==42)
        parent=torch.load(parent_info['path'],map_location='cpu',weights_only=True)
        cfg=json.loads((experiment/'configs/swin_w8_seed42.json').read_text())
        results=[]
        for condition in CONDITIONS:
            seed_everything(42)
            model=build(cfg['model'],condition,parent)
            common_parameters_equal(model,parent)
            model=model.cuda().train();optimizer=torch.optim.Adam(model.parameters(),lr=2e-4,betas=(.9,.99))
            durations=[];branch_gradients={}
            torch.cuda.reset_peak_memory_stats()
            for step in range(6):
                torch.cuda.synchronize();started=time.perf_counter()
                optimizer.zero_grad(set_to_none=True)
                prediction=model(lr);loss=torch.nn.functional.l1_loss(prediction,hr)
                if not torch.isfinite(loss):raise FloatingPointError('Nonfinite smoke loss')
                loss.backward()
                if not all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters()):
                    raise FloatingPointError('Missing/nonfinite branch gradient')
                if step==0:
                    for role,key in [('cab','.conv_block.'),('oca','.overlap_attn.')]:
                        gradients=[p.grad.detach().double().square().sum() for n,p in model.named_parameters() if key in n]
                        if gradients:
                            branch_gradients[role]=float(torch.stack(gradients).sum().sqrt())
                            if branch_gradients[role]<=0:raise RuntimeError('Inactive branch')
                optimizer.step();torch.cuda.synchronize()
                if step>=2:durations.append(time.perf_counter()-started)
            train_peak=torch.cuda.max_memory_allocated()/2**20
            loss_value=float(loss);del prediction,loss
            model.eval();torch.cuda.reset_peak_memory_stats()
            with torch.inference_mode():
                prediction=model(full_lr)
                if not prediction.isfinite().all() or prediction.shape[-2:]!=tuple(2*s for s in full_lr.shape[-2:]):
                    raise RuntimeError('Maximum full-image output is invalid')
            torch.cuda.synchronize()
            peak=torch.cuda.max_memory_allocated()/2**20
            result=dict(condition=condition,parameters=sum(p.numel() for p in model.parameters()),
                cached_batch_seconds_per_step=statistics.median(durations),timed_steps=4,
                train_peak_mib=train_peak,maximum_full_image_peak_with_optimizer_mib=peak,
                maximum_validation_id=max_id,maximum_lr_shape=list(full_lr.shape),loss=loss_value,
                first_step_branch_gradient_l2=branch_gradients)
            results.append(result);print(result,flush=True)
            del model,optimizer,prediction
            torch.cuda.empty_cache()
        write_json(experiment/'probes/gpu_smoke.json',dict(status='passed',source_sha256=code_hash(),
            lane=lane,results=results,scope='Six smoke optimizer steps per condition only; these weights are discarded. Formal runs independently reset the common untrained template.',
            conditions='FP32,TF32off,deterministic; batch8 LR64; inference retains optimizer and gradients; full image without tiling/TTA.'))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--experiment',type=Path,required=True)
    parser.add_argument('--lane',required=True);args=parser.parse_args();probe(args.experiment,args.lane)
