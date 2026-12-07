"""Numerical lineage, common initialization, gradients and exact resume contracts."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch

from sr.backbones.large import HATx2
from sr.backbones.swinir import SwinIR
from sr.prepare import assign_splits, scan_pairs
from sr.utils import atomic_save, file_hash, write_json
from sr_lineage.common import code_hash, tree_hash
from sr_lineage.models import CONDITIONS, build, common_parameters_equal, network_arguments
from sr_lineage.train import train

PJ = Path(__file__).resolve().parents[1]


def tiny_config(checkpoint=False):
    return dict(network=dict(img_size=64, in_chans=3, upscale=2, embed_dim=12,
        depths=[2], num_heads=[3], mlp_ratio=2, compress_ratio=3, squeeze_factor=3,
        conv_scale=.01, overlap_ratio=.5, img_range=1., upsampler='pixelshuffle',
        resi_connection='1conv', drop_path_rate=0.), activation_checkpoint=checkpoint,
        attention_window_batch_size=64)


def make_parent(config):
    torch.manual_seed(42)
    model = build(config, 'hat_w16')
    return dict(model=model.state_dict(), step=0, initialization_type='random_untrained_full_hat_w16',
                model_config=config)


class LineageContracts(unittest.TestCase):
    def test_baselines_match_original_swinir_on_native_and_padded_inputs(self):
        config = tiny_config()
        parent = make_parent(config)
        for name, window in [('swin_w8',8),('swin_w16',16)]:
            model = build(config,name,parent).eval()
            args = network_arguments(config)
            args.pop('compress_ratio'); args.pop('squeeze_factor')
            args.pop('conv_scale'); args.pop('overlap_ratio')
            original = SwinIR(window_size=window, **args).eval()
            own = dict(model.named_parameters())
            self.assertEqual(set(own), set(dict(original.named_parameters())))
            original.load_state_dict({**original.state_dict(), **own}, strict=True)
            for shape in [(17,19),(64,64)]:
                x=torch.rand(1,3,*shape)
                with torch.no_grad():
                    torch.testing.assert_close(model(x), original(x), atol=1e-7, rtol=1e-6)

    def test_full_model_matches_original_hat(self):
        config=tiny_config()
        model=build(config,'hat_w16').eval()
        original=HATx2(window_size=16,**network_arguments(config)).eval()
        original.load_state_dict(model.state_dict(),strict=True)
        with torch.no_grad():
            x=torch.rand(1,3,31,35)
            torch.testing.assert_close(model(x),original(x),atol=0,rtol=0)

    def test_common_initialization_and_absence_of_disabled_parameters(self):
        config=tiny_config(); parent=make_parent(config)
        for name,profile in CONDITIONS.items():
            model=build(config,name,parent)
            common_parameters_equal(model,parent)
            names=list(dict(model.named_parameters()))
            self.assertEqual(any('.conv_block.' in n for n in names),profile['cab'])
            self.assertEqual(any('.overlap_attn.' in n for n in names),profile['oca'])

    def test_each_enabled_branch_has_finite_nonzero_gradients(self):
        config=tiny_config(); parent=make_parent(config)
        for name,profile in CONDITIONS.items():
            model=build(config,name,parent).train()
            prediction=model(torch.rand(2,3,32,32))
            prediction.square().mean().backward()
            gradients={n:p.grad for n,p in model.named_parameters()}
            self.assertTrue(all(g is not None and torch.isfinite(g).all() for g in gradients.values()))
            for enabled,key in [(profile['cab'],'.conv_block.'),(profile['oca'],'.overlap_attn.')]:
                if enabled:
                    self.assertGreater(sum(float(g.square().sum()) for n,g in gradients.items() if key in n),0)

    def test_recomputation_preserves_forward_and_backward(self):
        config=tiny_config(); model=build(config,'hat_w16').train()
        recomputed=build(tiny_config(True),'hat_w16').train()
        recomputed.load_state_dict(model.state_dict(),strict=True)
        x=torch.rand(1,3,32,32)
        a=model(x); b=recomputed(x)
        torch.testing.assert_close(a,b,atol=0,rtol=0)
        a.square().mean().backward(); b.square().mean().backward()
        for p,q in zip(model.parameters(),recomputed.parameters()):
            torch.testing.assert_close(p.grad,q.grad,atol=0,rtol=0)

    def test_new_training_resume_matches_uninterrupted(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); rng=np.random.default_rng(42)
            for split,names in [('Train',['001','002','003']),('Test',['004'])]:
                folder=root/'data/Canon'/split/'2';folder.mkdir(parents=True)
                for name in names:
                    lr=rng.integers(0,256,(32,36,3),dtype=np.uint8)
                    Image.fromarray(lr).save(folder/(name+'_LR2.png'))
                    Image.fromarray(lr.repeat(2,0).repeat(2,1)).save(folder/(name+'_HR.png'))
            manifest=root/'manifest.json'
            write_json(manifest,dict(format_version=1,scale=2,data_root=str(root/'data'),
                samples=assign_splits(scan_pairs(root/'data'),.34,42)))
            cfg=dict(model=tiny_config(),training=dict(seed=42,patch_size=16,batch_size=1,max_steps=4,
                learning_rate=2e-4,min_learning_rate=1e-6,validate_every=2,log_every=1,num_workers=0,
                cache_images=3,betas=[.9,.99],module_diagnostics_every=2),
                evaluation=dict(border=0,data_range=1.,ssim_win_size=11,ssim_sigma=1.5))
            parent=make_parent(cfg['model'])
            parent.update(source_sha256=tree_hash(PJ/'sr'),manifest_sha256=file_hash(manifest))
            parent_path=root/'parent.pt';atomic_save(parent,parent_path)
            for path in [root/'interrupted',root/'full']:
                (path/'configs').mkdir(parents=True);(path/'status').mkdir()
                config_path=path/'configs/task.json';write_json(config_path,cfg)
                write_json(path/'plan.json',dict(source_sha256=code_hash(),manifest=str(manifest),
                    manifest_sha256=file_hash(manifest),data_root=str(root/'data'),module_seed=42,
                    tasks=[dict(name='task',variant='hat_w16',family='hat',config_sha256=file_hash(config_path),
                        parent=dict(path=str(parent_path),sha256=file_hash(parent_path),source=str(PJ),
                            source_sha256=tree_hash(PJ/'sr')))]))
            with contextlib.redirect_stdout(io.StringIO()):
                train(root/'interrupted','task',stop_after=2,device_name='cpu')
                train(root/'interrupted','task',device_name='cpu')
                train(root/'full','task',device_name='cpu')
            a=torch.load(root/'interrupted/runs/task/checkpoints/last.pt',weights_only=True)
            b=torch.load(root/'full/runs/task/checkpoints/last.pt',weights_only=True)
            self.assertEqual(a['step'],4);self.assertEqual(a['best_step'],b['best_step'])
            for key in a['model']:
                torch.testing.assert_close(a['model'][key],b['model'][key],atol=0,rtol=0)


if __name__=='__main__':
    torch.set_num_threads(2)
    unittest.main()
