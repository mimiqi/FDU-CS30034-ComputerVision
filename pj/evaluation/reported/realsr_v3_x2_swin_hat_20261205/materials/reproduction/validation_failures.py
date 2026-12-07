"""Exploratory validation failure candidates; existing display PNGs only.

Ranks all41 validation images by the CAB-W16 PSNR difference averaged over
three training seeds. Does not choose tests, checkpoints or new configurations.
"""
import csv
import importlib.util
import json
import os
from pathlib import Path
import statistics
import sys

os.umask(0o007)
ROOT=Path('/inspurfs/group/mayuexin/chenlx/CGproj')
E=ROOT/'outputs/zhongym2024/realsr_v3_x2_swin_hat_20261205'
M=E/'materials_20261207'
PUB=ROOT/'FDU-CS30034-ComputerVision/pj/evaluation/reported/realsr_v3_x2_swin_hat_20261205/materials'
sys.path.insert(0,str(E/'source'))
import numpy as np
import torch
from PIL import Image
from sr.data import read_rgb
from sr.engine import bicubic
from sr.utils import file_hash,write_json
from sr_lineage.common import check_identity


def main():
    plan=check_identity(E)
    with (PUB/'tables/image_paired_effects.csv').open() as f:
        candidates=[r for r in csv.DictReader(f) if r['condition']=='cab_w16' and r['reference']=='swin_w16'
                    and r['split']=='val' and r['metric']=='psnr_rgb_db']
    assert len(candidates)==41
    candidates.sort(key=lambda r:float(r['delta_mean_over_seeds']))
    selected=candidates[:3]
    with (PUB/'tables/validation_failure_candidates.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(candidates[0]));w.writeheader();w.writerows(candidates)
    spec=importlib.util.spec_from_file_location('float_case_helpers',M/'source/materials_gpu.py')
    helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
    samples={s['id']:s for s in json.loads(Path(plan['manifest']).read_text())['samples']}
    with (Path(plan['reported'])/'per_image.csv').open() as f:
        all_official=[r for r in csv.DictReader(f) if r['split']=='val']
    official={(r['id'],r['condition']):r for r in all_official if r['seed']=='42'}
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    fig,axes=plt.subplots(3,7,figsize=(18,8),layout='constrained')
    selections=[]
    for i,r in enumerate(selected):
        sample=samples[r['id']];assert sample['split']=='val'
        hr=np.array(Image.open(Path(plan['data_root'])/sample['hr']).convert('RGB'))
        lr=read_rgb(Path(plan['data_root'])/sample['lr'])
        x,y=helper.crop_xy(hr)
        nearest=torch.nn.functional.interpolate(lr[None],scale_factor=2,mode='nearest')[0].permute(1,2,0).numpy()
        bic=bicubic(lr[None])[0].clamp(0,1).permute(1,2,0).numpy()
        views=[hr,nearest[y:y+128,x:x+128],bic[y:y+128,x:x+128]]
        for c in ['swin_w16','cab_w16','hat_w16']:
            path=E/'evaluations/val'/(c+'_seed42')/'images'/(sample['id']+'.png')
            image=np.array(Image.open(path).convert('RGB'));views.append(image[y:y+128,x:x+128])
        views.append(hr[y:y+128,x:x+128])
        titles=[Path(sample['id']).name+f"\nmean ΔCAB {float(r['delta_mean_over_seeds']):+.4f} dB",'LR (nearest ×2)','Bicubic',
            'W16\n'+f"{float(official[sample['id'],'swin_w16']['psnr_rgb_db']):.3f} dB",
            'CAB\n'+f"{float(official[sample['id'],'cab_w16']['psnr_rgb_db']):.3f} dB",
            'HAT\n'+f"{float(official[sample['id'],'hat_w16']['psnr_rgb_db']):.3f} dB",'HR']
        for j,(view,title) in enumerate(zip(views,titles)):
            axes[i,j].imshow(view,interpolation='nearest');axes[i,j].set_title(title,fontsize=9);axes[i,j].axis('off')
        axes[i,0].add_patch(Rectangle((x,y),128,128,fill=False,edgecolor='#ff3a30',lw=1))
        seed_delta={}
        for seed in [42,7,2026]:
            a=next(v for v in all_official if v['id']==sample['id'] and v['condition']=='cab_w16' and v['seed']==str(seed))
            b=next(v for v in all_official if v['id']==sample['id'] and v['condition']=='swin_w16' and v['seed']==str(seed))
            seed_delta[str(seed)]=float(a['psnr_rgb_db'])-float(b['psnr_rgb_db'])
        assert abs(statistics.mean(seed_delta.values())-float(r['delta_mean_over_seeds']))<1e-9
        selections.append(dict(id=sample['id'],camera=sample['camera'],mean_psnr_delta_over_three_seeds=float(r['delta_mean_over_seeds']),
            seed_psnr_deltas=seed_delta,crop_xy=[x,y],side_hr=128,display_seed=42))
    fig.suptitle('Exploratory validation failures: three lowest CAB-W16 mean effects among all41 images\nSelection uses three-seed mean PSNR; display uses fixed seed42 and uint8 SR PNGs. Whole-image scores use original float evaluation.',fontsize=11)
    fig.savefig(PUB/'figures/validation_failure_cases.png',dpi=160)
    fig.savefig(PUB/'figures/validation_failure_cases.pdf')
    plt.close(fig)
    write_json(PUB/'validation_failure_selection.json',dict(scope='Exploratory validation-only material; selected after evaluation.',
        selection='Three lowest CAB-W16 whole-image PSNR effects, averaged over the three training seeds.',
        crop='Original fixed128HR grid; maximize mean absolute HR gradient, independent of model gains.',
        images_are='Display PNGs; no new float regional/error metric is calculated from them.',
        interpretation=['A negative effect averaged over three seeds can coexist with a positive seed42 effect.','A whole-image PSNR decrease does not imply that every crop is worse. Crop selection is independent of model errors.'],
        source_per_image_sha256=file_hash(Path(plan['reported'])/'per_image.csv'),
        script_sha256=file_hash(__file__),test_images_used=False,training_updates=0,cases=selections))
    print(json.dumps(selections,indent=2),flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    main()
