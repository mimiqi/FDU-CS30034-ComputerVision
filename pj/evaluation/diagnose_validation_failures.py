"""Validation-only failure review; reuse selected weights and existing display PNGs.

Official per-image float scores remain separate from exploratory PNG diagnostics.
The optional export reconstructs five small selected models without training.
"""
import argparse
import csv
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys

PJ = Path(__file__).resolve().parents[1]
ROOT = PJ.parent.parent
OUT = ROOT / 'outputs/zhongym2024/realsr_v3_x2_failure_review_20261205'
PUB = PJ / 'evaluation/reported/realsr_v3_x2_failure_review_20261205'
OLD = ROOT / 'outputs/wangjm/realsr_v3_x2_joint_20261204'
WIDE = ROOT / 'outputs/zhongym2024/realsr_v3_x2_bias_context_20261205'
LARGE = ROOT / 'outputs/wangjm/realsr_v3_x2_parallel_20261203'
FIRST = ROOT / 'outputs/xiangfeng/realsr_v3_x2_20261202'
MANIFEST = FIRST / 'manifests/realsr_v3_x2_seed42.json'
MASKS = ROOT / 'outputs/zhongym2024/realsr_v3_x2_gate_intervention_20261205/mask_manifest.json'
DATA = Path('/storage/group/4dvlab/chenlx/CGproj/data/RealSR_V3_x2')
REGIONS = ('low_activity', 'coherent_edge', 'texture')
SMALL = {
    'EDSR': (OLD, 'edsr_base_seed42'),
    'EDSR-global': (OLD, 'edsr_global_seed42'),
    'EDSR-wide': (WIDE, 'edsr_nobias_global_d2_seed42'),
    'IMDN': (OLD, 'imdn_imdn_global_seed42'),
    'IMDN-local': (OLD, 'imdn_imdn_local_seed42'),
}
EXISTING = {
    'Bicubic': ROOT / 'outputs/zhongym2024/realsr_v3_x2_20261202/evaluations/bicubic_val',
    'SwinIR-light': FIRST / 'evaluations/val/swinir_light_finetuned',
    'HAT-L': LARGE / 'evaluations/val/hat_l_finetuned',
    'ATD-v2': LARGE / 'evaluations/val/atd_v2_finetuned',
    'MambaIRv2': LARGE / 'evaluations/val/mambairv2_finetuned/seed0',
    'ResShift': LARGE / 'evaluations/val/resshift_finetuned/seed0',
}


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rows(path):
    with Path(path).open(newline='') as handle:
        return list(csv.DictReader(handle))


def table(path, values):
    with Path(path).open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(values[0]))
        writer.writeheader()
        writer.writerows(values)


def sources():
    return {**{k: OUT / 'exports' / k for k in SMALL}, **EXISTING}


def export_one(name):
    import numpy as np
    import torch
    experiment, task = SMALL[name]
    sys.path.insert(0, str(experiment / 'source'))
    from sr.data import PairedImages
    from sr.evaluate import save_image
    from sr.metrics import rgb_metrics
    from sr.utils import seed_everything
    from sr_refine.common import check_identity
    from sr_refine.models import build
    plan = check_identity(experiment)
    checkpoint = experiment / 'runs' / task / 'checkpoints/best.pt'
    reference = experiment / 'evaluations/val' / task
    original = read(reference / 'summary.json')
    checkpoint_hash = sha(checkpoint)
    assert checkpoint_hash == original['checkpoint_sha256']
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    assert state['source_sha256'] == plan['source_sha256']
    assert state['manifest_sha256'] == sha(MANIFEST) == original['manifest_sha256']
    seed_everything(0)
    torch.set_num_threads(2)
    model = build(state['config']['model'], state['variant']).cuda().eval()
    model.load_state_dict(state['model'], strict=True)
    def model_hash():
        digest = hashlib.sha256()
        for key, value in sorted(model.state_dict().items()):
            digest.update(key.encode())
            digest.update(value.detach().cpu().contiguous().numpy().tobytes())
        return digest.hexdigest()
    before = model_hash()
    expected = {r['id']: r for r in rows(reference / 'per_image.csv')}
    destination = OUT / 'exports' / name
    measured, max_delta = [], {'psnr_rgb_db': 0., 'ssim_rgb': 0.}
    pairs = PairedImages(MANIFEST, 'val', DATA)
    with torch.inference_mode():
        for index in range(len(pairs)):
            lr, hr, sample_id = pairs[index]
            prediction = model(lr[None].cuda())[0].float().cpu()
            scores = rgb_metrics(prediction, hr, state['config']['evaluation'])
            for metric, tolerance in [('psnr_rgb_db', 1e-6), ('ssim_rgb', 1e-8)]:
                delta = abs(scores[metric] - float(expected[sample_id][metric]))
                max_delta[metric] = max(max_delta[metric], delta)
                if delta > tolerance:
                    raise ValueError(f'{name} {sample_id} {metric}: changed by {delta}')
            save_image(destination / 'images' / (sample_id + '.png'), prediction)
            measured.append(dict(id=sample_id, **scores))
            print(f'{name}: {index+1}/{len(pairs)} validated', flush=True)
    assert model_hash() == before and sha(checkpoint) == checkpoint_hash
    assert len(measured) == 41 and all(np.isfinite(r['psnr_rgb_db']) for r in measured)
    table(destination / 'per_image.csv', measured)
    write(destination / 'summary.json', dict(original, method=name, split='val',
        reexport=dict(status='passed', reference=str(reference), max_metric_delta=max_delta,
            unchanged_parameter_hash=before, updated_utc=datetime.now(timezone.utc).isoformat())))


def export_all():
    lane = dict(account='zhongym2024', node='mayuexin01', job='1098971', index=0,
        gpu='GPU-a7f4b9be-fd50-1a76-b215-78ebba07e910', gres_index=6, device_minor=6)
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == lane['gpu']
    adapter = PJ / 'evaluation/allocation_joint_lane.py'
    spec = importlib.util.spec_from_file_location('allocation_mapping', adapter)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    OUT.mkdir(parents=True, exist_ok=True)
    lease = ROOT / 'outputs/xiangfeng/realsr_v3_x2_large_20261202/status' / ('gpu_' + lane['gpu'] + '.lock')
    with lease.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        write(OUT / 'gpu_preflight.json', module.preflight(lane))
        for name in SMALL:
            if (OUT / 'exports' / name / 'summary.json').exists():
                continue
            subprocess.run([sys.executable, '-B', __file__, '--export-one', name], check=True)
    write(OUT / 'export_status.json', dict(status='complete', models=list(SMALL), split='val',
        training_updates=0, gpu_processes_after=subprocess.check_output(['nvidia-smi', '-i', lane['gpu'],
            '--query-compute-apps=pid,process_name,used_gpu_memory', '--format=csv,noheader'], text=True)))


def rgb(path):
    import numpy as np
    from PIL import Image
    return np.asarray(Image.open(path).convert('RGB'), dtype=np.float32) / 255.


def gradients(value):
    import numpy as np
    from scipy.ndimage import sobel
    gray = value @ np.array([.299, .587, .114], dtype=np.float32)
    return np.stack([sobel(gray, axis=i, mode='reflect') / 8 for i in (0, 1)], axis=-1)


def metrics():
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    PUB.mkdir(parents=True, exist_ok=True)
    manifest = read(MANIFEST)
    samples = {r['id']: r for r in manifest['samples'] if r['split'] == 'val'}
    masks = {r['id']: r for r in read(MASKS)['masks']}
    assert set(masks) == set(samples) and len(samples) == 41
    folders, official, records, patch_records, provenance = sources(), {}, [], [], {}
    digest = hashlib.sha256()
    for name, path in folders.items():
        summary = read(path / 'summary.json')
        assert summary['split'] == 'val' and summary['manifest_sha256'] == sha(MANIFEST)
        data = {r['id']: r for r in rows(path / 'per_image.csv')}
        assert set(data) == set(samples)
        for metric in ('psnr_rgb_db', 'ssim_rgb'):
            assert abs(statistics.mean(float(r[metric]) for r in data.values()) - summary[metric]) < 1e-8
        official[name] = data
        provenance[name] = dict(path=str(path), summary_sha256=sha(path / 'summary.json'),
            per_image_sha256=sha(path / 'per_image.csv'), checkpoint_sha256=summary.get('checkpoint_sha256'),
            sampling_seed=summary.get('sampling_seed'), psnr_rgb_db=summary['psnr_rgb_db'], ssim_rgb=summary['ssim_rgb'])
    for number, (sample_id, sample) in enumerate(samples.items()):
        assert sha(DATA / sample['hr']) == sample['hr_sha256']
        assert sha(masks[sample_id]['path']) == masks[sample_id]['sha256']
        target = rgb(DATA / sample['hr'])
        labels = np.array(Image.open(masks[sample_id]['path']))
        assert labels.shape == target.shape[:2] and set(np.unique(labels)) <= {0, 1, 2}
        hr_gradient = gradients(target)
        height, width = labels.shape
        patch_grid = [(x, y) for y in range(0, height-127, 128) for x in range(0, width-127, 128)]
        for name, path in folders.items():
            image_path = path / 'images' / (sample_id + '.png')
            digest.update((name + sample_id + sha(image_path)).encode())
            prediction = rgb(image_path)
            assert prediction.shape == target.shape
            error = np.square(prediction.astype(np.float64) - target).mean(2)
            pg = gradients(prediction)
            for label, region in enumerate(REGIONS):
                mask = labels == label
                count = int(mask.sum())
                hg2 = np.square(hr_gradient[mask], dtype=np.float64).sum()
                pg2 = np.square(pg[mask], dtype=np.float64).sum()
                records.append(dict(id=sample_id, camera=sample['camera'], method=name, region=region,
                    pixels=count, sse=float(error[mask].sum()), mse=float(error[mask].mean()),
                    gradient_energy_ratio=pg2 / max(hg2, 1e-20),
                    gradient_cosine=float((hr_gradient[mask] * pg[mask]).sum(dtype=np.float64)) / max(math.sqrt(hg2*pg2), 1e-20)))
            for x, y in patch_grid:
                patch_records.append(dict(id=sample_id, camera=sample['camera'], method=name, x=x, y=y,
                    mse=float(error[y:y+128, x:x+128].mean()),
                    hr_gradient_energy=float(np.square(hr_gradient[y:y+128,x:x+128], dtype=np.float64).sum(2).mean())))
        print(f'PNG diagnostics: {number+1}/41', flush=True)
    aggregates = []
    for name in folders:
        for region in REGIONS:
            subset = [r for r in records if r['method'] == name and r['region'] == region]
            all_method = [r for r in records if r['method'] == name]
            aggregates.append(dict(method=name, region=region, images=len(subset),
                mean_image_mse=statistics.mean(r['mse'] for r in subset),
                pooled_mse=sum(r['sse'] for r in subset) / sum(r['pixels'] for r in subset),
                pooled_pixel_fraction=sum(r['pixels'] for r in subset) / sum(r['pixels'] for r in all_method),
                pooled_error_fraction=sum(r['sse'] for r in subset) / sum(r['sse'] for r in all_method),
                mean_gradient_energy_ratio=statistics.mean(r['gradient_energy_ratio'] for r in subset),
                mean_gradient_cosine=statistics.mean(r['gradient_cosine'] for r in subset)))
    official_table = [dict(method=name, **{k: value for k,value in data.items() if k in ('psnr_rgb_db','ssim_rgb')})
                      for name,data in provenance.items()]
    table(PUB / 'official_validation.csv', official_table)
    table(PUB / 'regional_per_image_png.csv', records)
    table(PUB / 'regional_summary_png.csv', aggregates)
    table(PUB / 'patches_png.csv', patch_records)
    per_image = [dict(id=sample_id, **{name:float(official[name][sample_id]['psnr_rgb_db']) for name in folders})
                 for sample_id in samples]
    table(PUB / 'official_per_image.csv', per_image)
    # Include every validation image in a contact sheet so chosen cases can be inspected in context.
    canvas = Image.new('RGB', (7*260, 6*194), 'white')
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype('/usr/share/fonts/dejavu-sans-fonts/DejaVuSans.ttf', 13)
    for index, (sample_id,sample) in enumerate(samples.items()):
        image = Image.open(DATA / sample['hr']).convert('RGB')
        image.thumbnail((250, 146))
        x, y = (index%7)*260, (index//7)*194
        canvas.paste(image,(x+(250-image.width)//2,y))
        draw.text((x+3,y+148), Path(sample_id).name, fill='black', font=font)
        draw.text((x+3,y+165), f"EDSR {float(official['EDSR'][sample_id]['psnr_rgb_db']):.2f} / ATD {float(official['ATD-v2'][sample_id]['psnr_rgb_db']):.2f}",fill='black',font=font)
    canvas.save(PUB / 'validation_contact_sheet.jpg', quality=92)
    write(PUB / 'analysis.json', dict(status='complete', split='val', image_count=41,
        manifest=str(MANIFEST), manifest_sha256=sha(MANIFEST), script_sha256=sha(__file__),
        mask_manifest=str(MASKS), mask_manifest_sha256=sha(MASKS), png_content_fingerprint=digest.hexdigest(),
        sources=provenance, regions=REGIONS, patch_side_hr=128, patch_border_policy='incomplete border strips omitted',
        conditions=['No training updates or test images.',
            'Official float metrics are copied and audited; regional/patch/gradient diagnostics use existing uint8 display PNGs.',
            'EDSR and IMDN training seed42; Mamba and ResShift sampling seed0, fixed before image diagnosis.',
            'Different pretraining, capacity, objectives and budgets; cross-method comparison is descriptive, not causal.',
            'Low-activity is the lowest40% of each image by fixed HR structure-tensor activity; not necessarily noise-free.',
            'Any selected failure cases are exploratory extremes, not representative improvement estimates.']))
    plot_regions(aggregates)


def plot_regions(aggregates):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    names = ['Bicubic','EDSR','EDSR-global','EDSR-wide','IMDN','IMDN-local','SwinIR-light','HAT-L','ATD-v2','MambaIRv2','ResShift']
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), layout='constrained')
    colors = ['#8795a1','#ce8849','#487ab1']
    data = {(r['method'],r['region']):r for r in aggregates}
    x = np.arange(len(names))
    for i,region in enumerate(REGIONS):
        values = [data[n,region]['mean_image_mse'] / data['EDSR',region]['mean_image_mse'] for n in names]
        axes[0].bar(x+(i-1)*.25, values, .25, color=colors[i], label=region)
        bottom = [sum(data[n,REGIONS[j]]['pooled_error_fraction'] for j in range(i)) for n in names]
        axes[1].bar(x, [data[n,region]['pooled_error_fraction'] for n in names], bottom=bottom, color=colors[i],label=region)
    axes[0].axhline(1,color='black',linewidth=.8)
    axes[0].set(title='Regional MSE relative to EDSR (lower is better)',ylabel='Mean of per-image regional MSE / EDSR')
    axes[1].set(title='Where the residual squared error remains',ylabel='Fraction of total RGB squared error',ylim=(0,1))
    for ax in axes:
        ax.set_xticks(x,names,rotation=55,ha='right')
        ax.legend(fontsize=8)
        ax.grid(axis='y',alpha=.2)
    fig.suptitle('41 validation images | PNG diagnostics only | Different training histories')
    fig.savefig(PUB / 'regional_errors.png',dpi=160)
    plt.close(fig)


def render():
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    values = rows(PUB / 'patches_png.csv')
    by_patch = {}
    for r in values:
        key = (r['id'], int(r['x']), int(r['y']))
        by_patch.setdefault(key,{})[r['method']] = float(r['mse'])
    official = {r['id']:r for r in rows(PUB / 'official_per_image.csv')}
    fixed_scenes = {'stone':'Nikon_166', 'fabric':'Nikon_069', 'repetition':'Canon_171'}
    selectors = []
    for case,scene in fixed_scenes.items():
        candidates = [k for k in by_patch if Path(k[0]).name == scene]
        if case == 'stone':
            key = max(candidates,key=lambda k:by_patch[k]['EDSR'])
            reason = 'Fixed difficult stone scene; largest EDSR patch MSE'
        else:
            key = max(candidates,key=lambda k:by_patch[k]['EDSR']-by_patch[k]['ATD-v2'])
            reason = 'Fixed fabric/repetition scene; largest ATD reduction in EDSR patch MSE'
        selectors.append((case,key,reason))
    remaining = [k for k in by_patch if Path(k[0]).name not in fixed_scenes.values()]
    selectors.extend([
        ('hard_large', max(remaining, key=lambda k:by_patch[k]['ATD-v2']), 'Largest ATD patch MSE outside the three fixed scenes'),
        ('fusion_regression', max(by_patch, key=lambda k:by_patch[k]['EDSR-wide']-by_patch[k]['EDSR']), 'Largest wide-fusion patch regression'),
        ('local_regression', max(by_patch, key=lambda k:by_patch[k]['IMDN-local']-by_patch[k]['IMDN']), 'Largest local-CCA patch regression'),
    ])
    samples = {r['id']:r for r in read(MANIFEST)['samples'] if r['split']=='val'}
    display = ['LR','EDSR','IMDN','SwinIR-light','HAT-L','ATD-v2','MambaIRv2','ResShift','HR']
    selections, shift_records = [], []
    for case,(sample_id,x,y),reason in selectors:
        sample = samples[sample_id]
        hr = rgb(DATA / sample['hr'])
        lr = rgb(DATA / sample['lr']).repeat(2,0).repeat(2,1)
        predictions = {n:rgb(p/'images'/(sample_id+'.png')) for n,p in sources().items()}
        views = dict(predictions,LR=lr,HR=hr)
        target = hr[y:y+128,x:x+128]
        fig,axes = plt.subplots(3,len(display),figsize=(20,6.8),layout='constrained')
        vmax=40.
        for col,name in enumerate(display):
            view = views[name]
            crop=view[y:y+128,x:x+128]
            axes[0,col].imshow(view)
            axes[0,col].add_patch(Rectangle((x,y),128,128,fill=False,edgecolor='#00ffff',linewidth=1))
            axes[0,col].set_title(name,fontsize=10)
            axes[1,col].imshow(crop,interpolation='nearest')
            error=np.abs(crop-target).mean(2)*255
            image=axes[2,col].imshow(error,vmin=0,vmax=vmax,cmap='inferno')
            axes[2,col].set_title(f'MAE {error.mean():.2f} / 255',fontsize=9)
            for ax in axes[:,col]:
                ax.axis('off')
        fig.colorbar(image,ax=axes[2,:],shrink=.6,label='RGB MAE x255')
        fig.suptitle(f'{case}: {Path(sample_id).name} | HR crop ({x},{y}),128x128 | {reason}\nValidation-only exploratory case; seed42 / sampling seed0. PNG diagnostics, no metric realignment.',fontsize=11)
        fig.savefig(PUB/(case+'.png'),dpi=135)
        plt.close(fig)
        focus = ['EDSR','IMDN','ATD-v2','MambaIRv2','ResShift','HR']
        fig,axes = plt.subplots(2,len(focus),figsize=(13.5,5.2),layout='constrained')
        for col,name in enumerate(focus):
            crop = views[name][y:y+128,x:x+128]
            axes[0,col].imshow(crop,interpolation='nearest')
            axes[0,col].set_title(name,fontsize=12)
            error = np.abs(crop-target).mean(2)*255
            image = axes[1,col].imshow(error,vmin=0,vmax=40,cmap='inferno')
            axes[1,col].set_title(f'MAE {error.mean():.2f}/255',fontsize=10)
            for ax in axes[:,col]:ax.axis('off')
        fig.colorbar(image,ax=axes[1,:],shrink=.6,label='RGB MAE x255')
        fig.suptitle(f'{Path(sample_id).name} | HR crop ({x},{y}),128x128 | Validation-only failure diagnosis\nDifferent training histories; PNG display errors, not official float scores',fontsize=11)
        fig.savefig(PUB/(case+'_focus.png'),dpi=145)
        plt.close(fig)
        # Compare small changes on the same crop and show their true magnitude.
        pairs=[('EDSR','EDSR-global'),('EDSR','EDSR-wide'),('IMDN','IMDN-local')]
        fig,axes=plt.subplots(3,5,figsize=(12,7.5),layout='constrained')
        for row,(base,changed) in enumerate(pairs):
            a=predictions[base][y:y+128,x:x+128]
            b=predictions[changed][y:y+128,x:x+128]
            axes[row,0].imshow(target,interpolation='nearest')
            axes[row,0].set_title('HR',fontsize=10)
            for col,arr,name in [(1,a,base),(2,b,changed)]:
                axes[row,col].imshow(arr,interpolation='nearest')
                axes[row,col].set_title(name,fontsize=10)
            axes[row,3].imshow(np.abs(b-a).mean(2)*255,vmin=0,vmax=5,cmap='magma')
            axes[row,3].set_title(f'|change|: {np.abs(b-a).mean()*255:.3f}/255\nscale 0..5/255',fontsize=9)
            delta=(np.square(b-target).mean(2)-np.square(a-target).mean(2))*255**2
            heat=axes[row,4].imshow(delta,vmin=-100,vmax=100,cmap='RdBu_r')
            axes[row,4].set_title(f'Squared-error change\nmean {delta.mean():+.2f}; red=worse',fontsize=9)
            for ax in axes[row]:ax.axis('off')
        fig.colorbar(heat,ax=axes[:,4],shrink=.6,label='Change in RGB MSE (8-bit levels squared)')
        fig.suptitle(f'{Path(sample_id).name} | Same fixed crop | Small module differences (PNG)',fontsize=12)
        fig.savefig(PUB/(case+'_modules.png'),dpi=150)
        plt.close(fig)
        for name,prediction in predictions.items():
            # Fixed central124x124 support for every one of25 candidate translations.
            central=target[2:-2,2:-2]
            scores=[]
            for dy in range(-2,3):
                for dx in range(-2,3):
                    candidate=prediction[y+2+dy:y+126+dy,x+2+dx:x+126+dx]
                    scores.append((float(np.square(candidate-central,dtype=np.float64).mean()),dx,dy))
            original=next(v[0] for v in scores if v[1:]==(0,0))
            best=min(scores)
            shift_records.append(dict(case=case,id=sample_id,method=name,x=x,y=y,
                best_dx=best[1],best_dy=best[2],diagnostic_psnr_gain_db=10*math.log10(original/max(best[0],1e-20))))
        selections.append(dict(case=case,id=sample_id,x=x,y=y,side_hr=128,reason=reason,
            per_patch_png_mse=by_patch[(sample_id,x,y)],official_full_image_psnr={n:float(v) for n,v in official[sample_id].items() if n!='id'},
            figure=case+'.png',focus_figure=case+'_focus.png',modules_figure=case+'_modules.png'))
    table(PUB/'translation_probe_png.csv',shift_records)
    write(PUB/'cases.json',dict(split='val',selections=selections,render_script_sha256=sha(__file__),
        translation_note='Post-hoc ±2HR-pixel integer translation on124x124 central support; diagnostic only, never replaces official scores. A best-shift gain alone does not prove LR-HR misregistration.'))


if __name__ == '__main__':
    os.umask(0o007)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--export-current',action='store_true')
    parser.add_argument('--export-one',choices=list(SMALL))
    parser.add_argument('--phase',choices=['metrics','render','all'],default='all')
    args=parser.parse_args()
    if args.export_one:export_one(args.export_one)
    elif args.export_current:export_all()
    else:
        if args.phase in ('metrics','all'):metrics()
        if args.phase in ('render','all'):render()
