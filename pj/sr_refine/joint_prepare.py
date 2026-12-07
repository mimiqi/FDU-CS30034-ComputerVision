"""Freeze scratch EDSR controls and official-start IMDN controls as new runs."""
import argparse
import json
import os
from pathlib import Path
import random
import shutil

import torch

from sr.model import build_model, load_pretrained
from sr.utils import atomic_save, file_hash, write_json
from .common import code_hash, record, tree_hash

ROOT = Path('/inspurfs/group/mayuexin/chenlx/CGproj')
PJ = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / 'outputs/wangjm/realsr_v3_x2_joint_20261204'
PYTHON = '/inspurfs/group/mayuexin/chenlx/miniconda3/envs/metrics/bin/python'


def prepare(experiment):
    os.umask(0o007)
    experiment = Path(experiment)
    if experiment.exists():
        raise FileExistsError('New source and protocol require a new experiment directory')
    manifest = ROOT / 'outputs/xiangfeng/realsr_v3_x2_20261202/manifests/realsr_v3_x2_seed42.json'
    original_run = ROOT / 'outputs/xiangfeng/realsr_v3_x2_20261202/runs/imdn'
    original = torch.load(original_run / 'checkpoints/best.pt', map_location='cpu', weights_only=True)
    official = original['initialization']
    if file_hash(official['path']) != official['sha256']:
        raise ValueError('Official IMDN weight changed')
    if tree_hash(original_run / 'source/sr') != original['source_sha256']:
        raise ValueError('Screening model source changed')
    if file_hash(manifest) != original['manifest_sha256']:
        raise ValueError('Screening model split differs')
    samples = json.loads(manifest.read_text())['samples']
    visualization_ids = {}
    for split in ('val', 'test'):
        rng = random.Random(42)
        visualization_ids[split] = [s['id'] for camera in ('canon', 'nikon')
            for s in rng.sample([s for s in samples if s['split'] == split and s['camera'].lower() == camera], 2)]
    experiment.mkdir(mode=0o2770)
    for name in ('source', 'initializations', 'configs', 'config_templates', 'runs', 'evaluations', 'status', 'logs', 'probes', 'reports'):
        (experiment / name).mkdir(mode=0o2770)
    for name in ('sr', 'sr_refine', 'tests'):
        shutil.copytree(PJ / name, experiment / 'source' / name,
                        ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    source = experiment / 'source'
    sr_hash = tree_hash(source / 'sr')
    manifest_hash = file_hash(manifest)
    known = dict(path='/storage/group/4dvlab/wangjiamin/unidp/UnionModel/demo/ablation_full_v8/hold_allocated_gpu.py',
                 sha256='a3880bd34f5502e0912ef95c1bf71f2447761685d2cf60e8b81dcde63f1b6f79')
    gpu_ids = ['GPU-acd30b83-6b7a-1347-adf9-2ce070ccafc4', 'GPU-5df38a9f-1ea6-cdbb-ca22-cd18def39784',
               'GPU-da8fd660-7508-8de8-c0c2-9e3e971265b6', 'GPU-19087750-9b2b-96b5-268e-a7b762ed2000']
    lanes = {f'edsr_{variant}': dict(account='wangjm', node='mayuexin01', job='1092387', index=i,
        gpu=gpu_ids[i], known_holders=[known], tasks=[], controls=[])
        for i, variant in enumerate(('base', 'mean', 'global', 'spatial'))}
    for i, condition in enumerate(('global', 'local')):
        lanes['imdn_' + condition] = dict(account='xiangfeng', node='ai_gpu08', job='1090719', index=i,
            gpu=['GPU-a3744e02-5dbd-857b-6359-b36d56f83358', 'GPU-dcdd95f3-5897-3e70-3472-9808048285d4'][i],
            tasks=[], controls=[])
    configs = {family: json.loads((PJ / f'configs/{family}_realsr_x2.json').read_text()) for family in ('edsr', 'imdn')}
    for cfg in configs.values():
        cfg['training']['module_diagnostics_every'] = 1000
    configs['edsr']['training']['max_steps'] = 60000
    configs['edsr']['model'].update(fusion_initialization='scaled_random_projection', fusion_projection_scale=.1)
    official_model = build_model(configs['imdn']['model'], 'imdn')
    imported = load_pretrained(official_model, official['path'])
    initial_path = experiment / 'initializations/imdn_official.pt'
    atomic_save(dict(format_version=1, variant='imdn', config=configs['imdn'], model=official_model.state_dict(),
        step=0, source_sha256=sr_hash, manifest_sha256=manifest_hash, initialization=imported), initial_path)
    parents = dict(imdn=dict(path=str(initial_path), sha256=file_hash(initial_path), source=str(source),
        source_sha256=sr_hash, step=0, type='original_official_weights', official=imported),
        imdn_screen=dict(path=str(original_run / 'checkpoints/best.pt'),
            sha256=file_hash(original_run / 'checkpoints/best.pt'), source=str(original_run / 'source'),
            source_sha256=original['source_sha256'], step=original['step'], type='completed20k_target_adapted_screen_only'))
    tasks = []
    for seed in (42, 7, 2026):
        edsr_cfg = json.loads(json.dumps(configs['edsr']))
        edsr_cfg['training']['seed'] = seed
        torch.manual_seed(seed)
        backbone = build_model(edsr_cfg['model'], 'base')
        initial = experiment / f'initializations/edsr_random_seed{seed}.pt'
        atomic_save(dict(format_version=1, variant='base', config=edsr_cfg, model=backbone.state_dict(), step=0,
            source_sha256=sr_hash, manifest_sha256=manifest_hash, initialization=dict(type='random', seed=seed)), initial)
        parent = dict(path=str(initial), sha256=file_hash(initial), source=str(source), source_sha256=sr_hash,
                      step=0, type='random_untrained_backbone', initialization_seed=seed)
        for condition in ('base', 'mean', 'global', 'spatial', 'imdn_global', 'imdn_local'):
            family = 'imdn' if condition.startswith('imdn') else 'edsr'
            name = f'{family}_{condition}_seed{seed}'
            cfg = json.loads(json.dumps(configs[family]))
            cfg['training']['seed'] = seed
            write_json(experiment / 'configs' / (name + '.json'), cfg)
            write_json(experiment / 'config_templates' / (name + '.json'), cfg)
            lane_name = 'edsr_' + condition if family == 'edsr' else condition
            task = dict(name=name, family=family, condition=condition, seed=seed,
                variant=condition if family == 'edsr' else 'imdn', lane=lane_name,
                module_seed=100000 + seed, parent=parent if family == 'edsr' else parents['imdn'],
                config_template_sha256=file_hash(experiment / 'config_templates' / (name + '.json')),
                initialization='random_scratch' if family == 'edsr' else 'original_official',
                resolve_local_from_validation=condition == 'imdn_local')
            tasks.append(task)
            lanes[lane_name]['tasks'].append(name)
    controls = [dict(name='screen_global', family='imdn_screen', splits=['val'])]
    for blocks, scope in (([4, 5, 6], 'tail3'), ([1, 2, 3, 4, 5, 6], 'all6')):
        for window in (15, 31):
            controls.append(dict(name=f'screen_{scope}_w{window}', family='imdn_screen',
                blocks=blocks, window=window, splits=['val']))
    lanes['imdn_global']['controls'] = ['screen_global', 'screen_tail3_w15', 'screen_all6_w15']
    lanes['imdn_local']['controls'] = ['screen_tail3_w31', 'screen_all6_w31']
    record(experiment / 'plan.json', dict(format_version=2, experiment_type='scratch_joint_and_official_reset',
        python=PYTHON, source_sha256=code_hash(), source_sr_sha256=sr_hash, module_seed=9153,
        manifest=str(manifest), manifest_sha256=manifest_hash,
        data_root='/storage/group/4dvlab/chenlx/CGproj/data/RealSR_V3_x2',
        parents=parents, tasks=tasks, controls=controls, lanes=lanes, visualization_ids=visualization_ids,
        rules=[
            '18 independent runs: EDSR4conditions x3seeds x60k updates; IMDN2conditions x3crop seeds x20k updates.',
            'EDSR random parent checkpoints contain only untrained weights. Same random backbone within seed, never a previous completed training output.',
            'Fusion branch initial tensors shared within seed; nonzero project scale0.1, zero project bias and zero gate logits. Mean/global/spatial have identical initial predictions; base shares backbone but has no added branch.',
            'All fresh Adam, L1, batch8 LR64, LR1e-4 cosine to1e-6, validation every1000 updates, step0 eligible. Same split and full-image float RGB metrics.',
            'All planned conditions and seeds reported, including negative results. Test never selects model settings.',
            'IMDN screen uses only validation and a previously completed20k adapted model; tail3/all6 CCA scopes x15/31windows. No screening test evaluations.',
            'Select best LOCAL validation PSNR regardless of whether global beats it; tie prefers smaller window then fewer converted blocks. Report global and entire local grid.',
            'After screen, all IMDN training resets to identical ORIGINAL official x2 weights; no adapted-screen weights enter training initialization.',
            'IMDN seeds change crop/augmentation and optimization trajectory with fixed official weights; EDSR seeds change random backbone, added modules and crop sequence.',
            'Per1000 updates record module effects and gradients on real training batches. Effect diagnostics do not alter loss or force spatial gate variation.',
            'Only verified lightweight holders may share chosen GPUs. Preserve holder/VLLM/other work; skip real or unknown workloads.',
            'Worker checks model source/config/checkpoint identity and holds shared GPU UUID lease. New allocations require an explicit recorded schedule update.',
        ]))
    for path in experiment.rglob('*'):
        path.chmod(0o2770 if path.is_dir() else 0o660)
    print(json.dumps(dict(experiment=str(experiment), runs=len(tasks), source_sha256=code_hash()), ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', type=Path, default=DEFAULT)
    args = parser.parse_args()
    prepare(args.experiment)
