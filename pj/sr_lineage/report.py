"""Publish audited, completed lineage cells; no test-based setting selection."""
import argparse
import csv
import fcntl
import json
from pathlib import Path
import random
import statistics

from sr.utils import file_hash, write_json
from .common import check_identity


def rows(path):
    with Path(path).open(newline='') as handle:return list(csv.DictReader(handle))


def table(path, values):
    if not values:return
    with Path(path).open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(values[0]));writer.writeheader();writer.writerows(values)


def publish(experiment):
    experiment=Path(experiment);plan=check_identity(experiment)
    with (experiment/'reports/publish.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        output=Path(plan['reported']);output.mkdir(parents=True,exist_ok=True)
        manifest=json.loads(Path(plan['manifest']).read_text())
        ids={s:{r['id'] for r in manifest['samples'] if r['split']==s} for s in ['val','test']}
        cameras={r['id']:r['camera'] for r in manifest['samples']}
        values=[];per_image=[];completed=[]
        for task in plan['tasks']:
            name=task['name'];state=experiment/'status'/(name+'.json')
            if not state.exists() or json.loads(state.read_text()).get('status')!='complete':continue
            run=experiment/'runs'/name;history=rows(run/'validation.csv')
            best=max(history,key=lambda r:float(r['psnr_rgb_db']))
            if int(rows(run/'train.csv')[-1]['step'])!=60000:raise ValueError('Incomplete declared budget')
            if file_hash(task['parent']['path'])!=task['parent']['sha256']:raise ValueError('Initialization changed')
            checkpoint=file_hash(run/'checkpoints/best.pt')
            for split in ['val','test']:
                folder=experiment/'evaluations'/split/name
                summary=json.loads((folder/'summary.json').read_text());data=rows(folder/'per_image.csv')
                if (summary['source_sha256']!=plan['source_sha256'] or summary['manifest_sha256']!=plan['manifest_sha256']
                    or summary['checkpoint_sha256']!=checkpoint or summary['checkpoint_step']!=int(best['step'])
                    or summary['parent']!=task['parent'] or {r['id'] for r in data}!=ids[split] or len(data)!=len(ids[split])):
                    raise ValueError('Evaluation identity or validation selection mismatch')
                for metric in ['psnr_rgb_db','ssim_rgb']:
                    if abs(statistics.mean(float(r[metric]) for r in data)-summary[metric])>1e-9:
                        raise ValueError('Per-image mean mismatch')
                values.append(dict(name=name,condition=task['condition'],seed=task['seed'],split=split,
                    parameters=summary['parameters'],selected_step=summary['checkpoint_step'],
                    psnr_rgb_db=summary['psnr_rgb_db'],ssim_rgb=summary['ssim_rgb']))
                for r in data:
                    per_image.append(dict(name=name,condition=task['condition'],seed=task['seed'],split=split,
                        id=r['id'],camera=cameras[r['id']],psnr_rgb_db=float(r['psnr_rgb_db']),ssim_rgb=float(r['ssim_rgb'])))
                destination=output/'records'/name/split;destination.mkdir(parents=True,exist_ok=True)
                for filename in ['summary.json','per_image.csv']:
                    # Content-only atomic publication avoids cross-account timestamp ownership issues.
                    temporary=destination/(filename+'.tmp');temporary.write_bytes((folder/filename).read_bytes())
                    temporary.replace(destination/filename)
            for filename in ['train.csv','validation.csv','config.json','environment.json','module_diagnostics.csv']:
                path=run/filename
                if path.exists():(output/'records'/name/filename).write_bytes(path.read_bytes())
            completed.append(name)
        table(output/'comparison.csv',values);table(output/'per_image.csv',per_image)
        aggregate=[];paired=[]
        for condition in plan['parameters']:
            for split in ['val','test']:
                selected=[r for r in values if r['condition']==condition and r['split']==split]
                if not selected:continue
                aggregate.append(dict(condition=condition,split=split,seeds=len(selected),
                    psnr_mean=statistics.mean(r['psnr_rgb_db'] for r in selected),
                    psnr_sample_sd=statistics.stdev(r['psnr_rgb_db'] for r in selected) if len(selected)>1 else '',
                    ssim_mean=statistics.mean(r['ssim_rgb'] for r in selected),
                    ssim_sample_sd=statistics.stdev(r['ssim_rgb'] for r in selected) if len(selected)>1 else ''))
        for condition,reference in plan['contrasts']:
            for split in ['val','test']:
                for metric in ['psnr_rgb_db','ssim_rgb']:
                    delta={}
                    for seed in [42,7,2026]:
                        a=next((r for r in values if r['condition']==condition and r['split']==split and r['seed']==seed),None)
                        b=next((r for r in values if r['condition']==reference and r['split']==split and r['seed']==seed),None)
                        if a and b:delta[seed]=a[metric]-b[metric]
                    if len(delta)==3:
                        paired.append(dict(condition=condition,reference=reference,split=split,metric=metric,
                            delta_seed42=delta[42],delta_seed7=delta[7],delta_seed2026=delta[2026],
                            delta_mean=statistics.mean(delta.values()),delta_sample_sd=statistics.stdev(delta.values()),
                            positive_seeds=sum(v>0 for v in delta.values())))
        table(output/'aggregate.csv',aggregate);table(output/'paired_effects.csv',paired)
        write_json(output/'plan.json',plan)
        status=dict(status='complete' if len(completed)==len(plan['tasks']) else 'in_progress',
            completed_cells=len(completed),declared_cells=len(plan['tasks']),completed=completed,
            experiment=str(experiment),source_sha256=plan['source_sha256'],
            initialization=plan['initialization_note'],limitations=plan['limitations'])
        if len(completed)==len(plan['tasks']):
            plots(experiment,output,plan)
        write_json(output/'status.json',status);write_json(experiment/'reports/publisher.json',status)
        print(status,flush=True)


def plots(experiment,output,plan):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    from PIL import Image
    fig,axes=plt.subplots(1,2,figsize=(13,5),layout='constrained')
    for condition in plan['parameters']:
        histories=[rows(experiment/'runs'/t['name']/'validation.csv') for t in plan['tasks'] if t['condition']==condition]
        steps=sorted({int(r['step']) for history in histories for r in history if int(r['step'])>0})
        scores=[statistics.mean(float(r['psnr_rgb_db']) for history in histories for r in history if int(r['step'])==s) for s in steps]
        axes[0].plot(steps,scores,label=condition)
        histories=[rows(experiment/'runs'/t['name']/'train.csv') for t in plan['tasks'] if t['condition']==condition]
        steps=sorted({int(r['step']) for history in histories for r in history})
        losses=[statistics.mean(float(r['l1']) for history in histories for r in history if int(r['step'])==s) for s in steps]
        axes[1].plot(steps,losses,label=condition)
    axes[0].set(ylabel='Validation RGB PSNR (dB)',title='Three-seed mean validation curves')
    axes[1].set(ylabel='Training L1',yscale='log',title='Three-seed mean loss')
    for ax in axes:ax.set_xlabel('Updates');ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.savefig(output/'training_curves.png',dpi=160);plt.close(fig)
    manifest={r['id']:r for r in json.loads(Path(plan['manifest']).read_text())['samples']}
    selections=[]
    for split,ids in plan['figure_ids'].items():
        for sample_id in ids:
            sample=manifest[sample_id]
            target=np.asarray(Image.open(Path(plan['data_root'])/sample['hr']))
            h,w=target.shape[:2];side=128
            gray=target.astype(np.float32).mean(2)
            coords=[(x,y) for y in range(0,h-side+1,side) for x in range(0,w-side+1,side)]
            def activity(p):
                x,y=p;a=gray[y:y+side,x:x+side]
                return np.abs(np.diff(a,axis=0)).mean()+np.abs(np.diff(a,axis=1)).mean()
            x,y=max(coords,key=activity)
            names=list(plan['parameters']);views=[np.asarray(Image.open(experiment/'evaluations'/split/(n+'_seed42')/'images'/(sample_id+'.png'))) for n in names]+[target]
            fig,axes=plt.subplots(2,len(views),figsize=(17,6),layout='constrained')
            for col,(name,view) in enumerate(zip(names+['HR'],views)):
                axes[0,col].imshow(view);axes[0,col].set_title(name,fontsize=10)
                axes[1,col].imshow(view[y:y+side,x:x+side],interpolation='nearest')
                for ax in axes[:,col]:ax.axis('off')
            fig.suptitle(sample_id+' | fixed seed42 | HR-selected texture crop')
            path=output/(split+'_'+Path(sample_id).name+'.png');fig.savefig(path,dpi=145);plt.close(fig)
            selections.append(dict(split=split,id=sample_id,seed=42,crop_xy=[x,y],hr_side=side,figure=path.name))
    write_json(output/'figure_selection.json',dict(cases=selections,
        rule='Validation scene IDs declared before training; test IDs seed42 camera-stratified random. Crops maximize HR gradient on fixed128 grid; never select by method gains.'))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--experiment',type=Path,required=True)
    publish(parser.parse_args().experiment)
