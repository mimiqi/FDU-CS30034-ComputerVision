"""Tables, scientific figures and a material index; never writes a final report.

Use the immutable training/evaluation records. The independent GPU worker creates
float regional/case diagnostics; this script audits and packages those results.
"""
import argparse
import csv
from datetime import datetime
import hashlib
import html
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import statistics as st
import sys
import time
import traceback
from zoneinfo import ZoneInfo

os.umask(0o007)
ROOT=Path('/inspurfs/group/mayuexin/chenlx/CGproj')
PJ=ROOT/'FDU-CS30034-ComputerVision/pj'
E=ROOT/'outputs/zhongym2024/realsr_v3_x2_swin_hat_20261205'
M=E/'materials_20261207'
PUB=PJ/'evaluation/reported/realsr_v3_x2_swin_hat_20261205/materials'
sys.path.insert(0,str(E/'source'))
import numpy as np
import torch
from PIL import Image
from sr.data import PairedImages,read_rgb
from sr.engine import bicubic
from sr.metrics import metric_description,rgb_metrics
from sr.utils import file_hash,write_json,seed_everything
from sr_lineage.common import check_identity

LABELS={'bicubic':'Bicubic','swin_w8':'SwinIR W8','swin_w16':'SwinIR W16',
        'cab_w16':'W16 + CAB','oca_w16':'W16 + OCAB','hat_w16':'Full HAT'}
COLORS={'bicubic':'#888888','swin_w8':'#7963a0','swin_w16':'#636d80',
        'cab_w16':'#16856b','oca_w16':'#b87333','hat_w16':'#296bb1'}
BICUBIC={'val':ROOT/'outputs/zhongym2024/realsr_v3_x2_20261202/evaluations/bicubic_val',
         'test':ROOT/'outputs/zhongym2024/realsr_v3_x2_20261202/evaluations/bicubic'}


def read(path):return json.loads(Path(path).read_text())


def rows(path):
    with Path(path).open() as f:return list(csv.DictReader(f))


def table(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)


def pyplot():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    return plt


def export_figure(fig,name):
    (PUB/'figures').mkdir(parents=True,exist_ok=True)
    fig.savefig(PUB/'figures'/(name+'.png'),dpi=170)
    fig.savefig(PUB/'figures'/(name+'.pdf'))


def audited_baseline(plan):
    config=read(E/'configs/swin_w16_seed42.json');expected_protocol=metric_description(config['evaluation'])
    manifest=read(plan['manifest']);source=[];values=[];per_image=[]
    for split,folder in BICUBIC.items():
        summary=read(folder/'summary.json');data=rows(folder/'per_image.csv')
        assert summary['manifest_sha256']==plan['manifest_sha256']
        assert summary['protocol']==expected_protocol
        expected={s['id'] for s in manifest['samples'] if s['split']==split}
        assert {r['id'] for r in data}==expected and len(data)==len(expected)
        for k in ['psnr_rgb_db','ssim_rgb']:
            assert abs(st.mean(float(r[k]) for r in data)-summary[k])<1e-9
        source.append(dict(split=split,path=str(folder),summary_sha256=file_hash(folder/'summary.json'),
            per_image_sha256=file_hash(folder/'per_image.csv'),protocol_equal=True))
        values.append(dict(condition='bicubic',split=split,seeds=0,psnr_mean=summary['psnr_rgb_db'],
            psnr_sample_sd='',ssim_mean=summary['ssim_rgb'],ssim_sample_sd='',parameters=0))
        for r in data:per_image.append(dict(condition='bicubic',seed='',split=split,**r))
    return values,per_image,source


def stats():
    plan=check_identity(E);PUB.mkdir(parents=True,exist_ok=True)
    values,baseline,source=audited_baseline(plan)
    original=Path(plan['reported']);per_image=rows(original/'per_image.csv')
    for r in rows(original/'aggregate.csv'):
        assert int(r['seeds'])==3
        values.append(dict(r,parameters=plan['parameters'][r['condition']]))
    table(PUB/'tables/main_results.csv',values)
    shutil.copyfile(original/'paired_effects.csv',PUB/'tables/seed_paired_effects.csv')
    shutil.copyfile(original/'comparison.csv',PUB/'tables/individual_runs.csv')
    shutil.copyfile(original/'per_image.csv',PUB/'tables/model_per_image.csv')
    table(PUB/'tables/bicubic_per_image.csv',baseline)
    # Per-image effects average the three trained seeds before descriptive image summaries.
    image_effects=[];camera_effects=[];distributions=[]
    for condition,reference in plan['contrasts']:
        for split in ['val','test']:
            for metric in ['psnr_rgb_db','ssim_rgb']:
                grouped=[]
                for seed in [42,7,2026]:
                    a={r['id']:r for r in per_image if r['condition']==condition and r['seed']==str(seed) and r['split']==split}
                    b={r['id']:r for r in per_image if r['condition']==reference and r['seed']==str(seed) and r['split']==split}
                    assert set(a)==set(b)
                    grouped.append({i:float(a[i][metric])-float(b[i][metric]) for i in a})
                delta={i:st.mean(d[i] for d in grouped) for i in grouped[0]}
                camera={r['id']:r['camera'] for r in per_image if r['split']==split}
                for i,d in delta.items():image_effects.append(dict(condition=condition,reference=reference,split=split,
                    metric=metric,id=i,camera=camera[i],delta_mean_over_seeds=d))
                ds=list(delta.values())
                distributions.append(dict(condition=condition,reference=reference,split=split,metric=metric,
                    images=len(ds),positive_images=sum(d>0 for d in ds),mean=st.mean(ds),median=st.median(ds),
                    p10=float(np.quantile(ds,.1)),p90=float(np.quantile(ds,.9))))
                for cam in sorted(set(camera.values())):
                    ds=[d for i,d in delta.items() if camera[i]==cam]
                    camera_effects.append(dict(condition=condition,reference=reference,split=split,metric=metric,
                        camera=cam,images=len(ds),mean=st.mean(ds),positive_images=sum(d>0 for d in ds)))
    table(PUB/'tables/image_paired_effects.csv',image_effects)
    table(PUB/'tables/camera_paired_effects.csv',camera_effects)
    table(PUB/'tables/image_effect_distribution.csv',distributions)
    # Same-budget selected-checkpoint effects, plus exact-step sensitivity.
    selected=[];exact=[];budget_effects=[];curves=[]
    histories={t['name']:rows(E/'runs'/t['name']/'validation.csv') for t in plan['tasks']}
    for t in plan['tasks']:
        for r in histories[t['name']]:curves.append(dict(name=t['name'],condition=t['condition'],seed=t['seed'],**r))
    table(PUB/'tables/validation_curves.csv',curves)
    for budget in range(2000,60001,2000):
        for selection,destination in [('best_within_budget',selected),('exact_step',exact)]:
            current={}
            for t in plan['tasks']:
                h=histories[t['name']]
                r=max((r for r in h if int(r['step'])<=budget),key=lambda r:float(r['psnr_rgb_db'])) if selection=='best_within_budget' else next(r for r in h if int(r['step'])==budget)
                record=dict(condition=t['condition'],seed=t['seed'],budget=budget,selected_step=int(r['step']),
                    psnr_rgb_db=float(r['psnr_rgb_db']),ssim_rgb=float(r['ssim_rgb']))
                destination.append(record);current[t['name']]=record
            for c,ref in plan['contrasts']:
                ds=[current[f'{c}_seed{s}']['psnr_rgb_db']-current[f'{ref}_seed{s}']['psnr_rgb_db'] for s in [42,7,2026]]
                budget_effects.append(dict(condition=c,reference=ref,budget=budget,selection=selection,
                    delta_mean=st.mean(ds),delta_sample_sd=st.stdev(ds),positive_seeds=sum(d>0 for d in ds)))
    table(PUB/'tables/budget_selected.csv',selected);table(PUB/'tables/budget_exact.csv',exact)
    table(PUB/'tables/budget_effects.csv',budget_effects)
    write_json(PUB/'baseline_audit.json',dict(status='passed',sources=source,manifest_sha256=plan['manifest_sha256'],
        rule='Both cached Bicubic records match the frozen RGB protocol exactly, including unclipped interpolation followed by prediction clamp, float metrics and image-mean aggregation.'))
    plt=pyplot()
    fig,axes=plt.subplots(1,2,figsize=(13,4.7),layout='constrained')
    conditions=list(plan['parameters']);x=np.arange(len(conditions))
    for j,metric in enumerate(['psnr','ssim']):
        for split,offset,marker in [('val',-.1,'o'),('test',.1,'s')]:
            subset={r['condition']:r for r in values if r['split']==split}
            axes[j].errorbar(x+offset,[float(subset[c][metric+'_mean']) for c in conditions],
                yerr=[float(subset[c][metric+'_sample_sd']) for c in conditions],fmt=marker,capsize=4,label=split)
        axes[j].set_xticks(x,[LABELS[c] for c in conditions],rotation=20)
        axes[j].set_ylabel('RGB PSNR (dB)' if metric=='psnr' else 'RGB SSIM')
        axes[j].grid(axis='y',alpha=.2);axes[j].legend()
    fig.suptitle('Validation-selected checkpoints | three training seeds | bars: sample SD')
    export_figure(fig,'main_comparison');plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(13,4.8),layout='constrained')
    paired=rows(PUB/'tables/seed_paired_effects.csv')
    for split,offset in [('val',-.08),('test',.08)]:
        subset=[r for r in paired if r['split']==split and r['metric']=='psnr_rgb_db']
        axes[0].errorbar(np.arange(len(subset))+offset,[float(r['delta_mean']) for r in subset],
            yerr=[float(r['delta_sample_sd']) for r in subset],fmt='o',capsize=4,label=split)
    names=[LABELS[c]+'\n− '+LABELS[r] for c,r in plan['contrasts']]
    axes[0].set_xticks(range(len(names)),names,rotation=22,fontsize=8)
    axes[0].set_ylabel('Paired RGB PSNR difference (dB)');axes[0].legend()
    for c,ref in [('cab_w16','swin_w16'),('hat_w16','swin_w16'),('oca_w16','swin_w16')]:
        ds=sorted(float(r['delta_mean_over_seeds']) for r in image_effects if r['condition']==c and r['reference']==ref and r['split']=='test' and r['metric']=='psnr_rgb_db')
        axes[1].plot(np.arange(1,len(ds)+1)/len(ds),ds,label=LABELS[c]+' − W16',color=COLORS[c])
    axes[1].set(xlabel='Fraction of test images, sorted separately for each contrast',ylabel='Per-image PSNR difference, mean of three seeds (dB)')
    axes[1].legend(fontsize=8)
    for ax in axes:ax.axhline(0,color='#888888',lw=1);ax.grid(axis='y',alpha=.2)
    fig.suptitle('Seed consistency and distribution across all100 test images')
    export_figure(fig,'paired_effects');plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(13,4.8),layout='constrained')
    for c in conditions:
        hh=[histories[t['name']] for t in plan['tasks'] if t['condition']==c]
        steps=np.arange(2000,60001,2000)
        mat=np.array([[float(next(r for r in h if int(r['step'])==s)['psnr_rgb_db']) for s in steps] for h in hh])
        axes[0].plot(steps/1000,mat.mean(0),label=LABELS[c],color=COLORS[c]);axes[0].fill_between(steps/1000,mat.min(0),mat.max(0),alpha=.08,color=COLORS[c])
        tr=[rows(E/'runs'/t['name']/'train.csv') for t in plan['tasks'] if t['condition']==c]
        losses=np.array([[float(r['l1']) for r in h] for h in tr]);ts=np.array([int(r['step']) for r in tr[0]])
        # A 1000-update block mean of logged100-update means; equal seed weighting.
        axes[1].plot(ts.reshape(-1,10).mean(1)/1000,losses.mean(0).reshape(-1,10).mean(1),label=LABELS[c],color=COLORS[c])
    axes[0].set(ylabel='Validation RGB PSNR (dB)',title='Mean across three seeds; shaded min–max')
    axes[1].set(ylabel='Training L1',yscale='log',title='Mean across seeds,1000-update blocks')
    for ax in axes:ax.set_xlabel('Thousand updates');ax.grid(alpha=.2);ax.legend(fontsize=8)
    export_figure(fig,'training_curves');plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4.8),layout='constrained')
    for c,ref,color,style in [('cab_w16','swin_w16',COLORS['cab_w16'],'-'),('hat_w16','swin_w16',COLORS['hat_w16'],'-'),('oca_w16','swin_w16',COLORS['oca_w16'],'-'),('hat_w16','cab_w16','#333333','--')]:
        rs=[r for r in budget_effects if r['condition']==c and r['reference']==ref and r['selection']=='best_within_budget' and r['budget']>=10000]
        ax.plot([r['budget']/1000 for r in rs],[r['delta_mean'] for r in rs],style,color=color,label=LABELS[c]+' − '+LABELS[ref])
    ax.axhline(0,color='#888888',lw=1);ax.set(xlabel='Training budget (thousand updates)',ylabel='Paired validation RGB PSNR difference (dB)',title='Best validation checkpoint within each common budget')
    ax.grid(alpha=.2);ax.legend(fontsize=8);export_figure(fig,'budget_sensitivity');plt.close(fig)
    print('Final statistics, cached Bicubic audit and four figure pairs complete.',flush=True)


def baseline_regions():
    plan=check_identity(E);material=read(M/'plan.json')
    spec=importlib.util.spec_from_file_location('material_helpers',M/'source/materials_gpu.py')
    helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
    masks={r['id']:r for r in read(material['mask_manifest'])['masks']}
    pairs=PairedImages(plan['manifest'],'val',plan['data_root'])
    protocol=read(E/'configs/swin_w16_seed42.json')['evaluation']
    expected={r['id']:r for r in rows(BICUBIC['val']/'per_image.csv')}
    records=[];measured=[]
    for i in range(len(pairs)):
        lr,hr,sample_id=pairs[i]
        with torch.inference_mode():prediction=bicubic(lr[None])[0].clamp(0,1)
        scores=rgb_metrics(prediction,hr,protocol)
        for k,tol in material['metric_tolerances'].items():assert abs(scores[k]-float(expected[sample_id][k]))<=tol
        measured.append(dict(id=sample_id,**scores))
        target=hr.permute(1,2,0).numpy();sr=prediction.permute(1,2,0).numpy()
        entry=masks[sample_id];assert file_hash(entry['path'])==entry['sha256']
        labels=np.array(Image.open(entry['path']));err=np.square(sr.astype(np.float64)-target).mean(2)
        hg,pg=helper.gradient(target),helper.gradient(sr)
        for j,region in enumerate(material['regions']):
            mask=labels==j;h2=np.square(hg[mask],dtype=np.float64).sum();p2=np.square(pg[mask],dtype=np.float64).sum()
            records.append(dict(name='bicubic',condition='bicubic',seed='',id=sample_id,camera=pairs.samples[i]['camera'],region=region,pixels=int(mask.sum()),sse=float(err[mask].sum()),mse=float(err[mask].mean()),gradient_energy_ratio=float(p2/max(h2,1e-20)),gradient_cosine=float((hg[mask]*pg[mask]).sum(dtype=np.float64)/max(np.sqrt(h2*p2),1e-20))))
        if sample_id in plan['figure_ids']['val']:helper.case_arrays('bicubic','val',sample_id,prediction,hr)
        print('Bicubic region',i+1,'/41',flush=True)
    for sample_id in plan['figure_ids']['test']:
        sample=next(s for s in read(plan['manifest'])['samples'] if s['id']==sample_id)
        lr=read_rgb(Path(plan['data_root'])/sample['lr']);hr=read_rgb(Path(plan['data_root'])/sample['hr'])
        helper.case_arrays('bicubic','test',sample_id,bicubic(lr[None])[0].clamp(0,1),hr)
    table(M/'regional/bicubic/regions.csv',records);table(M/'regional/bicubic/per_image.csv',measured)
    write_json(M/'regional/bicubic/summary.json',dict(status='complete',images=41,rows=123,float_diagnostics=True,training_updates=0))


def diagnostics():
    plan=check_identity(E);material=read(M/'plan.json');allrows=[]
    for name in ['bicubic']+[t['name'] for t in plan['tasks']]:
        summary=read(M/'regional'/name/'summary.json');assert summary['status']=='complete'
        if name!='bicubic':assert summary['material_plan_sha256']==file_hash(M/'plan.json')
        data=rows(M/'regional'/name/'regions.csv');assert len(data)==123;allrows+=data
    table(PUB/'tables/regional_per_image_float.csv',allrows)
    aggregate=[];effects=[]
    for c in LABELS:
        for region in material['regions']:
            selected=[r for r in allrows if r['condition']==c and r['region']==region]
            # Equal image and seed weighting; pooled values are separately named.
            aggregate.append(dict(condition=c,region=region,images=41,seeds=0 if c=='bicubic' else 3,
                mean_image_mse=st.mean(float(r['mse']) for r in selected),
                pooled_mse=sum(float(r['sse']) for r in selected)/sum(int(r['pixels']) for r in selected),
                gradient_energy_ratio=st.mean(float(r['gradient_energy_ratio']) for r in selected),
                gradient_cosine=st.mean(float(r['gradient_cosine']) for r in selected)))
    for c,ref in plan['contrasts']:
        for region in material['regions']:
            ds=[];rel=[]
            for seed in [42,7,2026]:
                a=[r for r in allrows if r['condition']==c and r['seed']==str(seed) and r['region']==region]
                b=[r for r in allrows if r['condition']==ref and r['seed']==str(seed) and r['region']==region]
                av=st.mean(float(r['mse']) for r in a);bv=st.mean(float(r['mse']) for r in b)
                ds.append(av-bv);rel.append((av/bv-1)*100)
            effects.append(dict(condition=c,reference=ref,region=region,mse_delta_mean=st.mean(ds),
                mse_delta_sample_sd=st.stdev(ds),mse_reduction_seeds=sum(d<0 for d in ds),
                mean_seed_relative_mse_change_pct=st.mean(rel),**{f'relative_mse_change_seed{s}_pct':rel[j] for j,s in enumerate([42,7,2026])}))
    table(PUB/'tables/regional_summary_float.csv',aggregate);table(PUB/'tables/regional_paired_effects.csv',effects)
    bench=read(M/'benchmark.json');assert bench['status']=='complete' and len(bench['rows'])==10
    table(PUB/'tables/inference_cost.csv',[{k:v for k,v in r.items() if k!='raw_ms'} for r in bench['rows']])
    shutil.copyfile(M/'benchmark.json',PUB/'inference_cost_raw.json')
    plt=pyplot();fig,axes=plt.subplots(1,2,figsize=(13,4.8),layout='constrained')
    conditions=list(plan['parameters']);x=np.arange(5)
    lookup={(r['condition'],r['region']):r for r in aggregate}
    for j,region in enumerate(material['regions']):
        vals=[lookup[c,region]['mean_image_mse']/lookup['swin_w16',region]['mean_image_mse'] for c in conditions]
        axes[0].bar(x+(j-1)*.25,vals,.25,label=region)
    axes[0].axhline(1,color='#888888');axes[0].set_xticks(x,[LABELS[c] for c in conditions],rotation=20)
    axes[0].set(ylabel='Mean regional MSE / W16 (lower is better)',title='41 validation images × three seeds | float SR')
    axes[0].legend(fontsize=8)
    for size,marker in [(256,'o'),(512,'s')]:
        rs=[r for r in bench['rows'] if r['size']==size]
        axes[1].plot([r['median_ms'] for r in rs],[float(next(a['psnr_mean'] for a in rows(PUB/'tables/main_results.csv') if a['condition']==r['condition'] and a['split']=='test')) for r in rs],marker,linestyle='none',label=f'LR {size}×{size}')
        for r in rs:axes[1].annotate(LABELS[r['condition']],(r['median_ms'],float(next(a['psnr_mean'] for a in rows(PUB/'tables/main_results.csv') if a['condition']==r['condition'] and a['split']=='test'))),xytext=(3,3),textcoords='offset points',fontsize=7)
    axes[1].set(xlabel='Median forward time (ms), same A40',ylabel='Test RGB PSNR, three-seed mean (dB)',title='Quality and inference cost');axes[1].legend(fontsize=8)
    for ax in axes:ax.grid(axis='y',alpha=.2)
    export_figure(fig,'regional_and_cost');plt.close(fig)
    print('Regional tables and cost figures complete.',flush=True)


def render():
    plan=check_identity(E)
    plt=pyplot();from matplotlib.patches import Rectangle
    reference={r['id']:r for r in read(plan['manifest'])['samples']}
    records=[];case_metrics=[]
    official=rows(Path(plan['reported'])/'per_image.csv')
    scores={(r['split'],r['id'],r['condition']):r for r in official if r['seed']=='42'}
    for split,folder in BICUBIC.items():
        for r in rows(folder/'per_image.csv'):scores[split,r['id'],'bicubic']=r
    (PUB/'cases').mkdir(parents=True,exist_ok=True)
    for split,ids in plan['figure_ids'].items():
        for sample_id in ids:
            sample=reference[sample_id];hr=np.array(Image.open(Path(plan['data_root'])/sample['hr']).convert('RGB'))
            lr=read_rgb(Path(plan['data_root'])/sample['lr'])
            lr_display=torch.nn.functional.interpolate(lr[None],scale_factor=2,mode='nearest')[0].permute(1,2,0).numpy()
            bic=bicubic(lr[None])[0].clamp(0,1).permute(1,2,0).numpy()
            main=['swin_w16','cab_w16','hat_w16'];allc=list(plan['parameters'])
            case_data={c:np.load(M/'cases'/split/(c+'_seed42')/(Path(sample_id).name+'.npz')) for c in allc}
            case_data['bicubic']=np.load(M/'cases'/split/'bicubic'/(Path(sample_id).name+'.npz'))
            x,y=case_data['bicubic']['crop_xy'].tolist()
            for c in allc:assert case_data[c]['crop_xy'].tolist()==[x,y]
            for kind,conditions in [('main',main),('ablation',allc)]:
                names=['LR (nearest ×2)','Bicubic']+[LABELS[c] for c in conditions]+['HR']
                views=[lr_display,bic]+[np.array(Image.open(E/'evaluations'/split/(c+'_seed42')/'images'/(sample_id+'.png')).convert('RGB')) for c in conditions]+[hr]
                fig,axes=plt.subplots(3,len(views),figsize=(3*len(views),8.6),layout='constrained')
                err_names=['bicubic']+conditions
                vmax=float(np.quantile(np.concatenate([np.sqrt(case_data[c]['crop_mse']).ravel() for c in err_names]),.99))
                vmax=max(vmax,1e-6)
                for j,(name,view) in enumerate(zip(names,views)):
                    axes[0,j].imshow(view)
                    title=name
                    if 0<j<len(views)-1:
                        condition=err_names[j-1];score=scores[split,sample_id,condition]
                        title+=f"\n{float(score['psnr_rgb_db']):.3f} dB / {float(score['ssim_rgb']):.5f}"
                    axes[0,j].set_title(title,fontsize=10)
                    axes[0,j].add_patch(Rectangle((x,y),128,128,fill=False,edgecolor='#ff3a30',lw=1))
                    # Use float crops for Bicubic/models; full model PNGs are display only.
                    if j==0:crop=view[y:y+128,x:x+128]
                    elif j==len(views)-1:crop=hr[y:y+128,x:x+128]
                    else:crop=case_data[err_names[j-1]]['crop_sr']
                    axes[1,j].imshow(crop,interpolation='nearest')
                    if 0<j<len(views)-1:
                        im=axes[2,j].imshow(np.sqrt(case_data[err_names[j-1]]['crop_mse']),vmin=0,vmax=vmax,cmap='magma',interpolation='nearest')
                    else:axes[2,j].text(.5,.5,'Input' if j==0 else 'Reference',ha='center',va='center',transform=axes[2,j].transAxes)
                    for ax in axes[:,j]:ax.axis('off')
                fig.colorbar(im,ax=list(axes[2,1:-1]),shrink=.55,label='RGB RMSE\n(shared scale)')
                fig.suptitle(f'{Path(sample_id).name} | {split} | seed42 | HR crop ({x},{y}),128×128\nFull-image SR is display PNG; SR crops/errors use verified float outputs. LR is nearest-neighbor display only.',fontsize=11)
                dest=PUB/'cases'/f'{split}_{Path(sample_id).name}_{kind}.png';fig.savefig(dest,dpi=135);plt.close(fig)
                records.append(dict(split=split,id=sample_id,seed=42,kind=kind,crop_x=x,crop_y=y,side_hr=128,error_scale_max=vmax,file=str(dest.relative_to(PUB))))
            fig,axes=plt.subplots(1,4,figsize=(13,4.8),layout='constrained')
            error_conditions=['bicubic','swin_w16','cab_w16','hat_w16']
            full_max=max(1e-6,float(np.quantile(np.concatenate([np.sqrt(case_data[c]['mse_small']).ravel() for c in error_conditions]),.99)))
            for ax,c in zip(axes,error_conditions):
                im=ax.imshow(np.sqrt(case_data[c]['mse_small']),vmin=0,vmax=full_max,cmap='magma')
                ax.set_title(LABELS[c]);ax.axis('off')
                score=scores[split,sample_id,c]
                case_metrics.append(dict(split=split,id=sample_id,condition=c,seed='' if c=='bicubic' else 42,
                    psnr_rgb_db=float(score['psnr_rgb_db']),ssim_rgb=float(score['ssim_rgb']),
                    crop_x=x,crop_y=y,side_hr=128))
            fig.colorbar(im,ax=list(axes),shrink=.6,label='RGB RMS error (float; shared scale)')
            fig.suptitle(f'{Path(sample_id).name} | full-image residual | mean-area downsampled MSE, then square root\nShared99th-percentile display cap; numerical scores use original full-resolution float SR.',fontsize=10)
            fig.savefig(PUB/'cases'/f'{split}_{Path(sample_id).name}_global_error.png',dpi=150);plt.close(fig)
            for d in case_data.values():d.close()
            print('Rendered',sample_id,flush=True)
    table(PUB/'tables/case_selection.csv',records)
    table(PUB/'tables/case_metrics.csv',case_metrics)


def package():
    plan=check_identity(E);bench=read(M/'benchmark.json')
    regional=[read(M/'regional'/t['name']/'summary.json') for t in plan['tasks']]
    assert all(s['status']=='complete' for s in regional) and bench['status']=='complete'
    assert len(rows(PUB/'tables/case_selection.csv'))==20
    links=[]
    for path in sorted(PUB.rglob('*')):
        if path.is_file() and path.name not in ['manifest.json','index.html','status.json']:
            links.append(dict(path=str(path.relative_to(PUB)),bytes=path.stat().st_size,sha256=file_hash(path)))
    notes=dict(scope='Writing materials only; no final report drafted.',training_updates=0,
        primary_metrics='RGB float, clamp[0,1],no quantization,no crop,image-mean PSNR/SSIM; checkpoint chosen on41-image validation.',
        regions='Fixed HR masks: lowest40% structure-tensor activity=low_activity; coherent nonflat edges>=0.6; remaining nonflat=texture. Mean image MSE and pooled MSE separately named.',
        uncertainty='Seed SD describes three independent training runs. Per-image effects average seeds first. Descriptive image counts are not independent training replications.',
        limitations=['Fixed width/depth with unequal capacity; cannot isolate parameter-count contribution.','One dataset and one train/validation/test split; fixed60k recipe.','Region and fixed-case diagnostics describe error location; they do not prove a unique causal mechanism.','Test case IDs and HR crop selector were declared before training. Extra failure interpretation must identify post hoc choices.','Error color limits use pooled99th percentiles shared within each figure. Full-error maps downsample MSE by area before taking its square root. Main metrics use full-resolution float predictions.'],
        source_links=plan['sources'],experiment=str(E),material_run=str(M),material_plan_sha256=file_hash(M/'plan.json'),
        captions=[dict(figure='figures/main_comparison.png',point='Validation-selected final performance; show seed SD and include Bicubic from main_results.csv.'),
            dict(figure='figures/paired_effects.png',point='Seed-paired effect and distribution over every test image; image curves average three seeds first.'),
            dict(figure='figures/training_curves.png',point='Validation mean/min–max across seeds and L1 blocks; identical original60k schedule.'),
            dict(figure='figures/budget_sensitivity.png',point='Compare early and final budgets using one fixed validation selection rule; exact-step sensitivity is available in CSV.'),
            dict(figure='figures/regional_and_cost.png',point='Float SR regional MSE on validation and same-device inference cost; no optimizer/metric/save time in latency.'),
            dict(figure='cases/*_main.png',point='Fixed seed42 scenes, shared crop/scale; LR/Bicubic/W16/CAB/HAT/HR. Ablation figures add W8/OCAB.')])
    write_json(PUB/'material_notes.json',notes)
    write_json(PUB/'provenance.json',dict(source_sha256=plan['source_sha256'],manifest_sha256=plan['manifest_sha256'],
        gpu_script_sha256=read(M/'plan.json')['gpu_script_sha256'],cpu_script_sha256=file_hash(__file__),regional_checks=regional,
        benchmark_environment=bench['environment'],training_updates=0))
    # Include the notes/provenance in the final artifact inventory.
    links=[dict(path=str(p.relative_to(PUB)),bytes=p.stat().st_size,sha256=file_hash(p)) for p in sorted(PUB.rglob('*')) if p.is_file() and p.name not in ['manifest.json','index.html','status.json']]
    write_json(PUB/'manifest.json',dict(status='complete',created=datetime.now(ZoneInfo('Asia/Hong_Kong')).isoformat(),scope=notes['scope'],artifacts=links))
    head='<!doctype html><html lang="zh"><meta charset="utf-8"><title>SwinIR→HAT 素材索引</title><style>body{max-width:1200px;margin:32px auto;font:16px/1.6 sans-serif;color:#243040}img{max-width:100%;border:1px solid #ddd}a{color:#176ab5}table{border-collapse:collapse}td,th{border:1px solid #ddd;padding:7px}section{margin:32px 0}</style>'
    body='<h1>SwinIR→HAT · RealSR ×2 写作素材</h1><p>本页为素材索引，不是最终报告。图表、可编辑CSV、图注要点和来源记录按下列入口获取。</p><p><a href="material_notes.json">口径、图注与限制</a> · <a href="provenance.json">来源与复核</a> · <a href="manifest.json">文件与SHA256清单</a></p>'
    data=rows(PUB/'tables/main_results.csv')
    body+='<h2>测试集主表（三种子；Bicubic为确定性基线）</h2><table><tr><th>条件</th><th>PSNR/dB</th><th>种子SD/dB</th><th>SSIM</th></tr>'
    for r in data:
        if r['split']=='test':body+='<tr>'+''.join('<td>'+html.escape(v)+'</td>' for v in [LABELS[r['condition']],f"{float(r['psnr_mean']):.5f}",r['psnr_sample_sd'],f"{float(r['ssim_mean']):.6f}"])+'</tr>'
    body+='</table><h2>统计与曲线</h2>'
    for item in notes['captions'][:5]:
        name=item['figure'];body+='<section><p>'+html.escape(item['point'])+'</p><a href="'+name.replace('.png','.pdf')+'">PDF</a><img loading="lazy" src="'+name+'"></section>'
    body+='<h2>预定整图、局部与误差案例</h2>'
    for r in rows(PUB/'tables/case_selection.csv'):
        if r['kind']=='main':body+='<section><p>'+html.escape(Path(r['id']).name)+' · '+r['split']+' · <a href="'+r['file'].replace('_main.png','_ablation.png')+'">完整消融图</a> · <a href="'+r['file'].replace('_main.png','_global_error.png')+'">整图浮点误差</a></p><img loading="lazy" src="'+r['file']+'"></section>'
    body+='<h2>全部素材文件</h2><ul>'
    for r in links:body+='<li><a href="'+r['path']+'">'+html.escape(r['path'])+'</a></li>'
    (PUB/'index.html').write_text(head+body+'</ul></html>')
    print('Material package complete:',PUB/'index.html',flush=True)


def progress():
    existing=read(PUB/'manifest.json') if (PUB/'manifest.json').exists() else {}
    if existing.get('status')=='complete':return read(PUB/'status.json')
    states={role:read(M/'status'/(role+'.json')) if (M/'status'/(role+'.json')).exists() else {'status':'starting'}
        for role in ['seed42','seed7','seed2026','benchmark']}
    for role,s in states.items():
        if s.get('status') in ['complete','failed'] or 'pid' not in s:continue
        cmd=Path('/proc')/str(s['pid'])/'cmdline'
        if not cmd.exists() or str(M/'source/materials_gpu.py').encode() not in cmd.read_bytes():
            # Only relevant when progress/finalizer runs on the compute node.
            import socket
            if socket.gethostname().split('.')[0].replace('-','_')=='mayuexin01':
                states[role]=dict(s,status='failed',reason='Worker no longer active; inspect its preserved log.')
    checks=list((M/'regional').glob('*/summary.json'))
    current=dict(status='running',updated=datetime.now(ZoneInfo('Asia/Hong_Kong')).isoformat(),
        scope='Materials only; final report writing excluded.',roles=states,
        regional_cells_complete=sum(p.parent.name!='bicubic' and read(p)['status']=='complete' for p in checks),
        regional_cells_declared=15,baseline_complete=(M/'regional/bicubic/summary.json').exists(),
        final_training_cells=15,training_updates=0)
    write_json(PUB/'status.json',current)
    links=[p for p in sorted(PUB.rglob('*')) if p.is_file() and p.name not in ['index.html','status.json']]
    body='<!doctype html><meta charset="utf-8"><title>SwinIR→HAT 素材索引</title><style>body{max-width:1000px;margin:30px auto;font:16px/1.7 sans-serif}img{max-width:100%}</style><h1>SwinIR→HAT · 素材整理中</h1><p>最终报告撰写已移出范围。本页提供已完成素材；区域诊断、成本测试及最终打包仍在推进。</p>'
    body+='<p>区域诊断已完成 '+str(current['regional_cells_complete'])+'/15组；原训练15/15组已完成。</p><pre>'+html.escape(json.dumps(states,ensure_ascii=False,indent=2))+'</pre><ul>'
    for p in links:body+='<li><a href="'+str(p.relative_to(PUB))+'">'+html.escape(str(p.relative_to(PUB)))+'</a></li>'
    body+='</ul>'
    for p in sorted((PUB/'figures').glob('*.png')):body+='<img loading="lazy" src="'+str(p.relative_to(PUB))+'">'
    (PUB/'index.html').write_text(body)
    return current


def finish():
    deadline=time.monotonic()+10800
    while True:
        state=progress()
        failed={role:s for role,s in state['roles'].items() if s['status']=='failed'}
        if failed:raise RuntimeError('GPU material worker failed: '+json.dumps(failed))
        if all(s['status']=='complete' for s in state['roles'].values()) and state['baseline_complete']:break
        if time.monotonic()>deadline:raise TimeoutError('Material finalizer exceeded3hours; inputs preserved')
        time.sleep(30)
    diagnostics();render();package()
    write_json(PUB/'status.json',dict(status='complete',updated=datetime.now(ZoneInfo('Asia/Hong_Kong')).isoformat(),
        scope='Materials only; final report writing excluded.',regional_cells_complete=15,
        regional_images_verified=615,training_updates=0))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['stats','baseline-regions','diagnostics','render','package','progress','finish']);args=parser.parse_args()
    seed_everything(0);torch.set_num_threads(2)
    try:
        {'stats':stats,'baseline-regions':baseline_regions,'diagnostics':diagnostics,'render':render,'package':package,'progress':progress,'finish':finish}[args.action]()
    except BaseException:
        if args.action=='finish':
            write_json(PUB/'status.json',dict(status='failed',phase='material_finalizer',traceback=traceback.format_exc()))
        raise
