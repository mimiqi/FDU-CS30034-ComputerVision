import sys
from pathlib import Path
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sr_parallel.common import PairView, RankPatches, sample_indices, set_step_seed


class ParallelProtocols(unittest.TestCase):
    def test_global_batch_and_resume_indices_are_preserved(self):
        for world in (1, 2, 4):
            ranks = [sample_indices(7000, 8, world, rank, 3*(8//world)) for rank in range(world)]
            actual = []
            for step in range(3):
                for rank in range(world):
                    actual.extend(ranks[rank][step*(8//world):(step+1)*(8//world)])
            self.assertEqual(actual, list(range(7000*8, 7003*8)))
            source = list(range(7003*8))
            dataset = RankPatches(source, 7000, 7003, 8, world, world-1)
            self.assertEqual([dataset[i] for i in range(len(dataset))], ranks[-1])

    def test_validation_partition_never_pads_or_duplicates_images(self):
        class Pairs:
            samples = [dict(id=str(i)) for i in range(41)]
            def __len__(self): return len(self.samples)
            def __getitem__(self, i): return self.samples[i]['id']
        subsets = [PairView(Pairs(), rank, 4) for rank in range(4)]
        ids = [part[i] for part in subsets for i in range(len(part))]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(set(ids), {str(i) for i in range(41)})
        self.assertEqual([len(s) for s in subsets], [11, 10, 10, 10])

    def test_per_step_rng_is_independent_of_previous_steps(self):
        set_step_seed(42, 7001, 1, torch.device('cpu'))
        expected = torch.rand(10)
        set_step_seed(42, 123, 0, torch.device('cpu'))
        torch.rand(123)
        set_step_seed(42, 7001, 1, torch.device('cpu'))
        torch.testing.assert_close(torch.rand(10), expected, rtol=0, atol=0)
        set_step_seed(42, 7001, 0, torch.device('cpu'))
        self.assertFalse(torch.equal(torch.rand(10), expected))


if __name__ == '__main__':
    unittest.main()
