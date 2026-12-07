"""Prepare, verify and run independent SwinIR/HAT ablations on allocated GPUs."""
import argparse
from datetime import datetime
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import pwd
import re
import shutil
import socket
import subprocess
import sys
import traceback
import xml.etree.ElementTree as ET
from zoneinfo import ZoneInfo

ROOT = Path('/inspurfs/group/mayuexin/chenlx/CGproj')
PJ = ROOT / 'FDU-CS30034-ComputerVision/pj'
DEFAULT = ROOT / 'outputs/zhongym2024/realsr_v3_x2_swin_hat_20261205'
PYTHON = '/inspurfs/group/mayuexin/chenlx/miniconda3/envs/metrics/bin/python'
LEASES = ROOT / 'outputs/xiangfeng/realsr_v3_x2_large_20261202/status'


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def record(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    tmp.replace(path)


def scontrol(job):
    text = subprocess.check_output(['/opt/slurm/26.05.4/bin/scontrol','show','job','-d',str(job)],
        text=True,env=dict(os.environ,SLURM_CONF='/etc/slurm/slurm.conf'))
    fields = dict(re.findall(r'(?<!\S)([A-Za-z][A-Za-z0-9_]*)=(\S+)',text))
    return text,fields


def inspect(job):
    text,fields=scontrol(job)
    account=pwd.getpwuid(os.getuid()).pw_name
    node=socket.gethostname().split('.')[0].replace('-','_')
    if fields.get('UserId','').split('(')[0]!=account or fields.get('NodeList')!=node or fields.get('JobState')!='RUNNING':
        raise RuntimeError('Wrong allocation identity')
    sluid=fields['SLUID']
    if '/'+sluid+'/' not in Path('/proc/self/cgroup').read_text():
        raise RuntimeError('SSH shell not adopted into selected allocation')
    indices={i for group in re.findall(r'gpu:[^\s()]*\(IDX:([^)]+)\)',text)
        for part in group.split(',') for i in range(int(part.split('-')[0]),int(part.split('-')[-1])+1)}
    gres=[]
    for line in Path('/etc/slurm/gres.conf').read_text().splitlines():
        values=dict(re.findall(r'(\w+)=(\S+)',line.split('#',1)[0]))
        if values.get('NodeName')==node and values.get('Name')=='gpu':gres.append(values['File'])
    xml=ET.fromstring(subprocess.check_output(['nvidia-smi','-q','-x'],text=True))
    devices=[]
    for index,gpu in enumerate(xml.findall('gpu')):
        minor=int(gpu.findtext('minor_number'))
        gres_index=gres.index('/dev/nvidia'+str(minor))
        if gres_index not in indices:continue
        processes=[]
        for info in gpu.findall('.//process_info'):
            pid=int(info.findtext('pid')); folder=Path('/proc')/str(pid)
            owner=pwd.getpwuid(folder.stat().st_uid).pw_name
            args=(folder/'cmdline').read_bytes().decode().split('\0')
            holding='--base' in args and any(Path(a).name=='holding.yaml' for a in args)
            gg=args[0] in ['/public/home/xiangfeng/GrabGPU/gg','/public/home/xiangfeng/grabgpu/GrabGPU/gg']
            holder=(owner==account and (holding or (gg and account=='xiangfeng'))
                    and '/'+sluid+'/' in (folder/'cgroup').read_text())
            processes.append(dict(pid=pid,account=owner,args=args,known_holder=holder))
        devices.append(dict(account=account,node=node,job=str(job),index=index,gpu=gpu.findtext('uuid'),
            gres_index=gres_index,device_minor=minor,
            free_mib=int(gpu.findtext('fb_memory_usage/free').split()[0]),processes=processes))
    return dict(account=account,node=node,job=str(job),scontrol=text,fields=fields,devices=devices)


def preflight(lane):
    inspected=inspect(lane['job'])
    device=next(d for d in inspected['devices'] if d['gpu']==lane['gpu'])
    for key in ['account','node','job','index','gres_index','device_minor']:
        if device[key]!=lane[key]:raise RuntimeError('GPU allocation mapping changed: '+key)
    if device['free_mib']<36000 or any(not p['known_holder'] for p in device['processes']):
        raise RuntimeError('Actual/foreign/unknown GPU workload or insufficient VRAM; do not launch')
    remaining=(datetime.fromisoformat(inspected['fields']['EndTime']).replace(tzinfo=ZoneInfo('Asia/Shanghai'))-
               datetime.now(ZoneInfo('Asia/Shanghai'))).total_seconds()
    if remaining<lane.get('required_seconds',3600):
        raise RuntimeError('Allocation remaining time is shorter than declared lane estimate')
    return dict(device=device,remaining_seconds=remaining,scontrol=inspected['scontrol'])


def prepare(experiment):
    import random
    import torch
    sys.path.insert(0,str(PJ))
    from sr_lineage.models import build,CONDITIONS
    from sr_lineage.common import code_hash,tree_hash
    from sr.utils import atomic_save
    if (experiment/'plan.json').exists():raise FileExistsError('Plan already exists')
    for name in ['source','controllers','parents','configs','status','logs','probes','reports']:
        (experiment/name).mkdir(parents=True,exist_ok=True)
    for name in ['sr','sr_lineage']:
        shutil.copytree(PJ/name,experiment/'source'/name,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    shutil.copyfile(__file__,experiment/'controllers/swin_hat_hpc.py')
    manifest=ROOT/'outputs/xiangfeng/realsr_v3_x2_20261202/manifests/realsr_v3_x2_seed42.json'
    model=dict(network=dict(img_size=64,in_chans=3,upscale=2,embed_dim=180,depths=[6]*6,
        num_heads=[6]*6,mlp_ratio=2,compress_ratio=3,squeeze_factor=30,conv_scale=.01,
        overlap_ratio=.5,img_range=1.,upsampler='pixelshuffle',resi_connection='1conv',drop_path_rate=.1),
        activation_checkpoint=True,attention_window_batch_size=64)
    training=dict(patch_size=64,batch_size=8,max_steps=60000,learning_rate=2e-4,
        min_learning_rate=1e-6,betas=[.9,.99],validate_every=2000,log_every=100,
        num_workers=2,cache_images=64,validation_cache_images=41,validate_initial=True,
        module_diagnostics_every=2000)
    protocol=dict(border=0,data_range=1.,ssim_win_size=11,ssim_sigma=1.5)
    tasks=[];parameters={}
    for seed in [42,7,2026]:
        torch.manual_seed(seed)
        template=build(model,'hat_w16')
        parent=dict(model=template.state_dict(),model_config=model,step=0,seed=seed,
            initialization_type='random_untrained_full_hat_w16',
            source_sha256=tree_hash(PJ/'sr'),manifest_sha256=sha(manifest))
        parent_path=experiment/'parents'/f'hat_random_seed{seed}.pt';atomic_save(parent,parent_path)
        info=dict(path=str(parent_path),sha256=sha(parent_path),source=str(experiment/'source'),
            source_sha256=tree_hash(PJ/'sr'),step=0,type='random_untrained_full_hat_w16',seed=seed)
        for condition in CONDITIONS:
            name=f'{condition}_seed{seed}'
            cfg=dict(model=model,training=dict(training,seed=seed),evaluation=protocol)
            path=experiment/'configs'/(name+'.json');record(path,cfg)
            tasks.append(dict(name=name,variant=condition,condition=condition,family='hat',seed=seed,
                module_seed=seed,config_sha256=sha(path),parent=info))
            if seed==42:
                candidate=build(model,condition,parent)
                parameters[condition]=sum(p.numel() for p in candidate.parameters())
                del candidate
        del template,parent
    data=read(manifest)
    visualization_ids={split:[r['id'] for r in data['samples'] if r['split']==split] for split in ['val','test']}
    figure_ids={'val':['RealSR(V3)/Nikon/Train/2/Nikon_069','RealSR(V3)/Nikon/Train/2/Nikon_166',
        'RealSR(V3)/Canon/Train/2/Canon_171','RealSR(V3)/Canon/Train/2/Canon_077'],'test':[]}
    rng=random.Random(42)
    for camera in ['canon','nikon']:
        ids=[r['id'] for r in data['samples'] if r['split']=='test' and r['camera']==camera]
        rng.shuffle(ids);figure_ids['test'].extend(ids[:3])
    plan=dict(format_version=1,experiment_type='swinir_to_hat_realSR_mechanism_replication',
        python=PYTHON,source_sha256=code_hash(),source_sr_sha256=tree_hash(PJ/'sr'),
        controller_sha256=sha(experiment/'controllers/swin_hat_hpc.py'),manifest=str(manifest),
        manifest_sha256=sha(manifest),data_root=data['data_root'],module_seed=42,tasks=tasks,controls=[],
        parents={},parameters=parameters,lanes={},visualization_ids=visualization_ids,figure_ids=figure_ids,
        reported=str(PJ/'evaluation/reported/realsr_v3_x2_swin_hat_20261205'),
        initialization_note='Every condition loads the same untrained full HAT-w16 template for its seed, then removes CAB/OCAB. Window8 crops the shared relative-offset bias table. Fresh Adam in every run; no trained checkpoint continuation.',
        research_scope='Replicate author architecture mechanisms on RealSR V3x2 RGB, not the original DIV2K syntheticx4 Y-channel numerical scores.',
        sources=['https://arxiv.org/html/2205.04437v3','https://github.com/XPixelGroup/HAT','https://github.com/JingyunLiang/SwinIR'],
        contrasts=[['swin_w16','swin_w8'],['cab_w16','swin_w16'],['oca_w16','swin_w16'],
                   ['hat_w16','swin_w16'],['hat_w16','cab_w16'],['hat_w16','oca_w16']],
        limitations=['CAB/OCAB change parameter counts and cost; fixed width/depth is not a parameter-matched causal control.',
            'No ImageNet/DIV2K pretraining. Validation selects checkpoints; test never selects settings.',
            'SingleGPU per independent run; parallel runs on distinct allocated idle/holder-only GPUs.',
            'FP32,TF32off,deterministic; RHAG activation recomputation and independent-window inference batching preserve model semantics.'])
    record(experiment/'plan.json',plan)
    for p in [experiment,*experiment.rglob('*')]:
        if not p.is_symlink():p.chmod(0o2770 if p.is_dir() else 0o660)
    print(json.dumps(dict(experiment=str(experiment),source_sha256=plan['source_sha256'],parameters=parameters),indent=2))


def execute(experiment,module,args,log_name,lane):
    plan=read(experiment/'plan.json')
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=lane['gpu'],PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1',
        OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',CUBLAS_WORKSPACE_CONFIG=':4096:8')
    cache=ROOT/'.cache'/lane['account']
    env.update(TORCH_HOME=str(cache/'torch'),MPLCONFIGDIR=str(cache/'matplotlib'))
    with (experiment/'logs'/(log_name+'.log')).open('a') as handle:
        subprocess.run([plan['python'],'-B','-u','-m',module,'--experiment',str(experiment),*args],
            cwd=experiment/'source',env=env,stdout=handle,stderr=subprocess.STDOUT,check=True)


def worker(experiment,lane_name):
    plan=read(experiment/'plan.json');lane=plan['lanes'][lane_name]
    if sha(__file__)!=plan['controller_sha256']:raise RuntimeError('Controller changed')
    smoke=read(experiment/'probes/gpu_smoke.json')
    if smoke['status']!='passed' or smoke['source_sha256']!=plan['source_sha256']:
        raise RuntimeError('Frozen source has not passed GPU smoke validation')
    status=experiment/'status'/('lane_'+lane_name+'.json')
    with (experiment/'status'/('lane_'+lane_name+'.lock')).open('a') as local, (LEASES/('gpu_'+lane['gpu']+'.lock')).open('a') as gpu:
        fcntl.flock(local,fcntl.LOCK_EX|fcntl.LOCK_NB);fcntl.flock(gpu,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            record(experiment/'probes'/(lane_name+'_preflight.json'),preflight(lane))
            record(status,dict(status='starting',pid=os.getpid(),lane=lane))
            for name in lane['tasks']:
                target=experiment/'status'/(name+'.json')
                if target.exists() and read(target).get('status')=='complete':continue
                preflight(dict(lane,required_seconds=3600))
                record(status,dict(status='training',pid=os.getpid(),name=name,lane=lane))
                execute(experiment,'sr_lineage.train',['--task',name],name+'_train',lane)
                record(target,dict(status='evaluating',name=name))
                for split in ['val','test']:
                    execute(experiment,'sr_lineage.evaluate',['--name',name,'--split',split],name+'_'+split,lane)
                record(target,dict(status='complete',name=name))
                execute(experiment,'sr_lineage.report',[],name+'_report',dict(lane,gpu=''))
            record(status,dict(status='complete',pid=os.getpid(),lane=lane))
        except BaseException:
            record(status,dict(status='failed',pid=os.getpid(),lane=lane,traceback=traceback.format_exc()))
            raise


if __name__=='__main__':
    os.umask(0o007)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['prepare','inspect','worker','preflight'])
    parser.add_argument('--experiment',type=Path,default=DEFAULT)
    parser.add_argument('--job')
    parser.add_argument('--lane')
    args=parser.parse_args();experiment=args.experiment.resolve()
    if args.action=='prepare':prepare(experiment)
    elif args.action=='inspect':print(json.dumps(inspect(args.job),indent=2))
    elif args.action=='preflight':print(json.dumps(preflight(read(experiment/'plan.json')['lanes'][args.lane]),indent=2))
    else:worker(experiment,args.lane)
