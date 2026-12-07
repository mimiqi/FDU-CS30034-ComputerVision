"""Freeze an explicitly controlled two-direction experiment before launch."""
import argparse
import json
import os
import random
import shutil
from pathlib import Path

import torch

from sr.utils import file_hash, write_json
from .common import code_hash, record, tree_hash

ROOT = Path('/inspurfs/group/mayuexin/chenlx/CGproj')
PJ = Path(__file__).resolve().parents[1]
PYTHON = '/inspurfs/group/mayuexin/chenlx/miniconda3/envs/metrics/bin/python'
EXPERIMENT = ROOT / 'outputs/wangjm/realsr_v3_x2_refinement_20261204'


def prepare(experiment=EXPERIMENT):
    os.umask(0o007)
    experiment = Path(experiment)
    if experiment.exists():
        raise FileExistsError('Use a new experiment directory')
    manifest = ROOT / 'outputs/xiangfeng/realsr_v3_x2_20261202/manifests/realsr_v3_x2_seed42.json'
    parents = {}
    paths = dict(edsr=ROOT / 'outputs/xiangfeng/realsr_v3_x2_review_20261202/runs/edsr_60k_seed42',
                 imdn=ROOT / 'outputs/xiangfeng/realsr_v3_x2_20261202/runs/imdn')
    for family, run in paths.items():
        path = run / 'checkpoints/best.pt'
        state = torch.load(path, map_location='cpu', weights_only=True)
        source = run / 'source'
        if state['source_sha256'] != tree_hash(source / 'sr'):
            raise ValueError('Parent source fingerprint mismatch')
        if state['manifest_sha256'] != file_hash(manifest):
            raise ValueError('Parent split mismatch')
        parents[family] = dict(path=str(path), sha256=file_hash(path), source=str(source),
            source_sha256=state['source_sha256'], step=state['step'],
            validation_psnr=state['validation_psnr'], variant=state['variant'])
    experiment.mkdir(mode=0o2770)
    for name in ('configs', 'source', 'runs', 'evaluations', 'status', 'logs', 'probes', 'reports'):
        (experiment / name).mkdir(mode=0o2770)
    for package in ('sr', 'sr_refine'):
        shutil.copytree(PJ / package, experiment / 'source' / package,
                        ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    shutil.copytree(PJ / 'tests', experiment / 'source/tests',
                    ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    for path in experiment.rglob('*'):
        path.chmod(0o2770 if path.is_dir() else 0o660)
    gpu_ids = ['GPU-acd30b83-6b7a-1347-adf9-2ce070ccafc4',
               'GPU-5df38a9f-1ea6-cdbb-ca22-cd18def39784',
               'GPU-da8fd660-7508-8de8-c0c2-9e3e971265b6',
               'GPU-19087750-9b2b-96b5-268e-a7b762ed2000']
    lanes = {str(i): dict(account='wangjm', node='mayuexin01', job='1092385',
                         index=i, gpu=gpu, tasks=[], controls=[])
             for i, gpu in enumerate(gpu_ids)}
    tasks = []
    for seed in (43, 2027):
        for variant in ('base', 'mean', 'global', 'spatial', 'imdn_global', 'imdn_local'):
            family = 'imdn' if variant.startswith('imdn') else 'edsr'
            lane = '2' if variant == 'imdn_global' else '3' if variant == 'imdn_local' else (
                '0' if variant in ('base', 'mean') else '1')
            name = f'{family}_{variant}_seed{seed}'
            parent = torch.load(parents[family]['path'], map_location='cpu', weights_only=True)
            cfg = json.loads(json.dumps(parent['config']))
            cfg['training'].update(seed=seed, max_steps=10000, learning_rate=2e-5,
                min_learning_rate=1e-6, validate_every=1000, log_every=100,
                num_workers=2, cache_images=365, validation_cache_images=41,
                validate_initial=True)
            if variant == 'imdn_local':
                cfg['model'].update(cca_scope='local', cca_window=63)
            write_json(experiment / 'configs' / (name + '.json'), cfg)
            tasks.append(dict(name=name, family=family, variant='imdn' if family == 'imdn' else variant,
                              condition=variant, seed=seed, lane=lane))
            lanes[lane]['tasks'].append(name)
    controls = [dict(name='edsr_parent', family='edsr', splits=['val', 'test']),
                dict(name='imdn_parent', family='imdn', splits=['val', 'test'])]
    controls += [dict(name=f'imdn_local_inference_w{w}', family='imdn', window=w,
                      splits=['val', 'test']) for w in (31, 63, 95)]
    lanes['0']['controls'] = ['edsr_parent']
    lanes['3']['controls'] = [c['name'] for c in controls if c['family'] == 'imdn']
    samples = json.loads(manifest.read_text())['samples']
    visualization_ids = {}
    for split in ('val', 'test'):
        rng = random.Random(42)
        visualization_ids[split] = [sample['id'] for camera in ('Canon', 'Nikon')
            for sample in rng.sample([s for s in samples if s['split'] == split and s['camera'].casefold() == camera.casefold()], 2)]
    record(experiment / 'plan.json', dict(format_version=1,
        purpose='Coursework extensions of established multi-scale selection and local aggregation mechanisms',
        source_sha256=code_hash(), source_sr_sha256=tree_hash(PJ / 'sr'),
        source_refine_sha256=tree_hash(PJ / 'sr_refine'), python=PYTHON,
        manifest=str(manifest), manifest_sha256=file_hash(manifest),
        data_root='/storage/group/4dvlab/chenlx/CGproj/data/RealSR_V3_x2',
        parents=parents, module_seed=9153, tasks=tasks, controls=controls, lanes=lanes,
        visualization_ids=visualization_ids,
        references=dict(multiscale='https://openaccess.thecvf.com/content_CVPR_2019/html/Li_Selective_Kernel_Networks_CVPR_2019_paper.html',
                        local_aggregation='https://github.com/megvii-research/TLC'),
        rules=[
            'Two continuation crop/augmentation seeds; fixed parent and fixed new-branch initialization. Not independent scratch/pretraining seeds.',
            '12 predeclared runs, 10k additional updates each, global batch8 LR64, L1, fresh Adam for every condition.',
            'EDSR parent selected on validation from the existing60k scratch schedule; IMDN parent from official-pretrained20k paired fine-tuning. Compare changes within each family.',
            'EDSR base/mean/global/spatial start with identical predictions through zero new projections; common added branch tensors; global/spatial identical parameter count.',
            'IMDN last IMDB6 CCA only: local mean and population std, window63 in training and inference, original1x1 transforms retained.',
            'Local moment borders replicate valid-window descriptors. Tiny variance floor1e-12 is explicit. Window covering both spatial axes uses exact original global CCA.',
            'Inference-only windows31/63/95: evaluate all on validation; select highest validation PSNR (smallest window breaks ties), evaluate that window only on test.',
            'The trained local window63 is predeclared independently of inference-only selection. Original global continued training is the budget control.',
            'Step0 is eligible for validation-based checkpoint selection. Report all cells including unchanged or worsened results.',
            'All metrics are full-image float RGB, prediction clamp, no uint8 scoring, no extra border crop, no TTA/tiling. Test does not select settings.',
            'Only current RUNNING allocated, idle GPUs may be used; known holders retained. Skip actual or unknown processes; never kill or cancel for resources.',
            'Prior-work mechanisms are legitimate starting points. Evaluate task suitability and explainable effects without claiming field-first novelty.',
        ]))
    print(json.dumps(dict(experiment=str(experiment), runs=len(tasks), source_sha256=code_hash(),
                          parents=parents), ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', type=Path, default=EXPERIMENT)
    args = parser.parse_args()
    prepare(args.experiment)
