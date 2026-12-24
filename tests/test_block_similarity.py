import importlib.util
import unittest
from pathlib import Path

import torch


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class TestBlockSimilarity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Load the Triton helpers without requiring the compiled attention kernels.
        path = Path(__file__).resolve().parents[1] / "spas_sage_attn" / "utils.py"
        spec = importlib.util.spec_from_file_location("sparge_utils", path)
        cls.utils = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.utils)

    def test_zero_rows_contribute_zero_but_still_count(self):
        x = torch.ones((1, 2, 128, 64), device="cuda", dtype=torch.float16)
        x[:, :, 0] = 0
        x[:, :, 64:] = 0
        # The first block's mean similarity is (63/64)^2. The second's is zero.
        thresholds = torch.tensor([0.95, 0.98], device="cuda")
        expected = torch.tensor([[[True, False], [False, False]]], device="cuda")
        _, plain = self.utils.get_pool_sim_triton_simmean(x, 64, thresholds)
        _, fused, _, _ = self.utils.get_pool_sim_triton_simmean_fuse_quant(x, None, 64, thresholds)
        torch.testing.assert_close(plain, expected)
        torch.testing.assert_close(fused, expected)

    def test_identical_tail_can_be_pruned(self):
        q = torch.ones((1, 1, 130, 64), device="cuda", dtype=torch.float16)
        k = q.clone()
        k[:, :, :64] = 2
        k[:, :, 128:] = -1
        mean = k.mean(dim=2, keepdim=True)
        # Both query blocks prefer the first key block. Padding must not force
        # the last two keys (or the last two queries) into dense attention.
        plain = self.utils.get_block_map_meansim(q, k - mean, cdfthreshd=None, topk=0.5)
        fused, *_ = self.utils.get_block_map_meansim_fuse_quant(
            q, k, mean.squeeze(2), cdfthreshd=None, topk=0.5
        )
        expected = torch.tensor([[[[True, False, False]] * 2]], device="cuda")
        torch.testing.assert_close(plain, expected)
        torch.testing.assert_close(fused, expected)
