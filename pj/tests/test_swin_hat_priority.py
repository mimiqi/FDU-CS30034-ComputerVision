"""Operational guards for supervisor adoption and checkpoint migration."""
import importlib.util
from pathlib import Path
import signal
import unittest
from unittest.mock import patch

SPEC = importlib.util.spec_from_file_location('priority_hpc',
    Path(__file__).resolve().parents[1] / 'evaluation/swin_hat_priority.py')
hpc = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(hpc)


class PrioritySafetyTests(unittest.TestCase):
    def process(self, pid=8123, task='oca_w16_seed7'):
        return dict(pid=pid, uid=1076, state='S', ppid=8122, pgid=8122,
            start_ticks=456, args=['python', '-m', 'sr_lineage.train',
                '--experiment', '/tmp/project', '--task', task],
            cgroup='0::/slurm/sAllocation/step_batch/user/task_0\n')

    def test_identity_rejects_reused_pid_and_foreign_owner(self):
        expected=self.process()
        with patch.object(hpc.os, 'getuid', return_value=1076):
            hpc.validate_process(expected,expected,Path('/tmp/project'),'train','oca_w16_seed7','sAllocation')
            for field,value in [('start_ticks',457),('uid',9999),('pid',8124)]:
                actual=dict(expected,**{field:value})
                with self.assertRaises(RuntimeError):
                    hpc.validate_process(actual,expected,Path('/tmp/project'),'train','oca_w16_seed7','sAllocation')

    def test_group_rejects_holder_or_unrelated_command(self):
        training=self.process()
        worker=dict(training,pid=8122,pgid=8122,args=['python','controller.py','worker',
            '--experiment','/tmp/project','--lane','ai_gpu09_0'])
        holder=dict(training,pid=8124,args=['python','main.py','--base','holding.yaml'])
        with patch.object(hpc.os, 'getuid', return_value=1076):
            self.assertEqual(hpc.checked_group([worker,training],worker,training,
                Path('/tmp/project'),'ai_gpu09_0','oca_w16_seed7','sAllocation'),8122)
            with self.assertRaises(RuntimeError):
                hpc.checked_group([worker,training,holder],worker,training,
                    Path('/tmp/project'),'ai_gpu09_0','oca_w16_seed7','sAllocation')

    def test_archive_failure_resumes_without_termination(self):
        sent=[]
        def failed_archive():
            raise RuntimeError('disk/archive failure')
        with self.assertRaises(RuntimeError):
            hpc.freeze_archive_terminate(8122,failed_archive,lambda pid,sig:sent.append((pid,sig)))
        self.assertEqual(sent,[(8122,signal.SIGSTOP),(8122,signal.SIGCONT)])

    def test_success_archives_before_termination(self):
        events=[]
        def archive():
            events.append('archive');return {'step':38000}
        result=hpc.freeze_archive_terminate(8122,archive,lambda pid,sig:events.append(sig))
        self.assertEqual(result,{'step':38000})
        self.assertEqual(events,[signal.SIGSTOP,'archive',signal.SIGTERM,signal.SIGCONT])

    def test_incomplete_or_wrong_checkpoint_is_rejected(self):
        state=dict(source_sha256='source',manifest_sha256='manifest',parent={'seed':7},
            config={'max_steps':60000},step=38000,model={},optimizer={},scheduler={},
            torch_rng=[],cuda_rng=[],best_model={})
        plan=dict(source_sha256='source',manifest_sha256='manifest');task=dict(parent={'seed':7})
        hpc.checkpoint_identity(state,plan,task,{'max_steps':60000},38000)
        for changed in [dict(state,step=36000),dict(state,source_sha256='other')]:
            with self.assertRaises(RuntimeError):
                hpc.checkpoint_identity(changed,plan,task,{'max_steps':60000},38000)
        missing=dict(state);missing.pop('optimizer')
        with self.assertRaises(RuntimeError):
            hpc.checkpoint_identity(missing,plan,task,{'max_steps':60000},38000)


if __name__ == '__main__':
    unittest.main()
