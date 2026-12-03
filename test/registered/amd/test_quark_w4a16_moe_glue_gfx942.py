"""gfx942 fused glue kernels of the Quark MXFP4 W4A16 MoE.

``quark_w4a16_moe_glue`` replaces three groups of tiny PyTorch ops around the W4A16
grouped GEMMs with one Triton kernel each. Each is checked here against the PyTorch
ops it replaces: the routing prep exactly (including ``-1`` ids of experts on other EP
ranks and stable order within an expert), the clamped SwiGLU-OAI against an fp32
reference, and the top_k reduction with NaN in the slots the GEMM never writes.
"""

import unittest

import torch

from sglang.srt.utils import is_gfx942_supported
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=30, suite="base-a-test-1-gpu-small-amd")

E, TOP_K = 128, 4


def _reference_route(topk_ids, topk_weights, num_experts):
    top_k = topk_ids.shape[1]
    flat_ids = topk_ids.reshape(-1).to(torch.int64)
    valid = flat_ids >= 0
    flat_ids = torch.where(valid, flat_ids, num_experts)
    combine = torch.argsort(flat_ids, stable=True).to(torch.int32)
    gather = torch.div(combine, top_k, rounding_mode="trunc")
    counts = torch.zeros(num_experts + 1, dtype=torch.int32, device=flat_ids.device)
    counts.scatter_add_(0, flat_ids, torch.ones_like(flat_ids, dtype=torch.int32))
    gammas = topk_weights.reshape(-1).to(torch.float32)[combine]
    return combine, gather, gammas, counts


def _random_ids(num_tokens, num_experts, ep_holes):
    ids = torch.stack(
        [torch.randperm(num_experts, device="cuda")[:TOP_K] for _ in range(num_tokens)]
    )
    if ep_holes:
        ids = torch.where(torch.rand(num_tokens, TOP_K, device="cuda") < 0.5, ids, -1)
    return ids


@unittest.skipUnless(is_gfx942_supported(), "gfx942 (MI300X / MI325X) only")
class TestQuarkW4A16MoeGlueGfx942(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        from sglang.srt.layers.quantization.quark.schemes import quark_w4a16_moe_glue

        cls.glue = quark_w4a16_moe_glue
        torch.manual_seed(0)

    def test_route_slots_matches_argsort_path(self):
        for num_tokens in (1, 2, 7, 28, 64, 256, 777, 1024):
            for id_dtype in (torch.int32, torch.int64):
                for weight_dtype in (torch.float32, torch.bfloat16):
                    for ep_holes in (False, True):
                        with self.subTest(
                            tokens=num_tokens,
                            ids=id_dtype,
                            weights=weight_dtype,
                            ep_holes=ep_holes,
                        ):
                            ids = _random_ids(num_tokens, E, ep_holes).to(id_dtype)
                            weights = torch.rand(num_tokens, TOP_K, device="cuda").to(
                                weight_dtype
                            )
                            ref = _reference_route(ids, weights, E)
                            out = self.glue.route_slots(ids, weights, E)
                            self.assertTrue(torch.equal(out[0], ref[0]))  # combine
                            self.assertTrue(torch.equal(out[1], ref[1].int()))  # gather
                            self.assertTrue(torch.equal(out[2], ref[2]))  # gammas
                            self.assertTrue(torch.equal(out[3], ref[3]))  # counts

    def test_route_slots_non_power_of_two_experts(self):
        ids = _random_ids(50, 100, True)
        weights = torch.rand(50, TOP_K, device="cuda")
        ref = _reference_route(ids, weights, 100)
        out = self.glue.route_slots(ids, weights, 100)
        for got, want in zip(out, ref):
            self.assertTrue(torch.equal(got, want.to(got.dtype)))

    def test_clamped_swiglu_oai_matches_fp32_reference(self):
        inter, alpha, limit = 1536, 1.702, 7.0
        for rows in (1, 4, 28, 256, 3000):
            with self.subTest(rows=rows):
                gate_up = (torch.randn(rows, 2 * inter, device="cuda") * 6).to(
                    torch.bfloat16
                )
                f = gate_up.float()
                gate = f[:, :inter].clamp(max=limit)
                up = f[:, inter:].clamp(-limit, limit)
                ref = gate * torch.sigmoid(alpha * gate) * (up + 1)
                out = self.glue.clamped_swiglu_oai(gate_up, inter, alpha, limit)
                self.assertEqual(
                    (out.dtype, tuple(out.shape)), (torch.bfloat16, (rows, inter))
                )
                torch.testing.assert_close(out.float(), ref, rtol=2**-7, atol=1e-3)

    def test_reduce_topk_skips_unwritten_slots(self):
        hidden = 6144
        for num_tokens in (1, 4, 28, 256, 1000):
            with self.subTest(tokens=num_tokens):
                ids = torch.randint(
                    -1, E, (num_tokens, TOP_K), device="cuda", dtype=torch.int32
                )
                rows = torch.randn(
                    num_tokens * TOP_K, hidden, device="cuda", dtype=torch.float32
                )
                rows[ids.reshape(-1) < 0] = float("nan")  # never written by the GEMM
                ref = (
                    rows.view(num_tokens, TOP_K, hidden)
                    .masked_fill((ids < 0).view(num_tokens, TOP_K, 1), 0)
                    .sum(dim=1)
                    .to(torch.bfloat16)
                )
                out = self.glue.reduce_topk(rows, ids, torch.bfloat16)
                self.assertFalse(torch.isnan(out).any().item())
                torch.testing.assert_close(
                    out.float(), ref.float(), rtol=2**-7, atol=1e-3
                )


if __name__ == "__main__":
    unittest.main()
