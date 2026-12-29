import math
from pathlib import Path
import runpy
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
LAB = {i: runpy.run_path(str(ROOT / f'p{i}/starter.py')) for i in range(1, 6)}


@unittest.skipUnless(torch.cuda.is_available(), 'NVIDIA CUDA required')
class IndependentGPUChecks(unittest.TestCase):
    def test_p1_against_cpu_autograd(self):
        torch.manual_seed(7)
        costs = torch.rand(3, 7, 11, dtype=torch.float32)
        for gamma in (0.1, 1.0):
            expected_values, expected_gradients = [], []
            for c in costs:
                x = c.double().requires_grad_()
                table = [[None for _ in range(12)] for _ in range(8)]
                inf = torch.tensor(float('inf'), dtype=torch.double)
                table[0][0] = torch.tensor(0., dtype=torch.double)
                for i in range(1, 8):
                    for j in range(1, 12):
                        prev = torch.stack([table[i-1][j] if i > 1 else inf,
                                            table[i][j-1] if j > 1 else inf,
                                            table[i-1][j-1] if i > 1 and j > 1 else (table[0][0] if (i,j) == (1,1) else inf)])
                        table[i][j] = x[i-1,j-1] - gamma * torch.logsumexp(-prev/gamma, 0)
                value = table[7][11]
                expected_values.append(value.detach())
                expected_gradients.append(torch.autograd.grad(value, x)[0])
            values, gradients = LAB[1]['align_gpu'](costs.cuda(), gamma)
            torch.testing.assert_close(values.cpu().double(), torch.stack(expected_values), rtol=2e-5, atol=2e-5)
            torch.testing.assert_close(gradients.cpu().double(), torch.stack(expected_gradients), rtol=1e-4, atol=2e-5)

    def test_p2_against_cpu(self):
        torch.manual_seed(7)
        x = torch.randn(31, 81)
        w1 = torch.randn(81, 128)
        w2 = torch.randn(128, 1)
        expected = (torch.relu(x.double() @ w1.double()) @ w2.double()).squeeze(-1)
        actual = LAB[2]['score_gpu'](x.cuda(), w1.cuda(), w2.cuda()).cpu().double()
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=2e-4)

    def test_p3_against_cpu_autograd(self):
        torch.manual_seed(7)
        x = torch.randn(2, 4)
        w = torch.randn(3, 4, 4)/2
        xc = x.double().requires_grad_()
        wc = w.double().requires_grad_()
        value = xc
        for wi in wc:
            value = torch.tanh(value @ wi)
        loss = value.mean()
        dx, dw = torch.autograd.grad(loss, (xc, wc))
        for policy in ('all', 'limited'):
            actual = LAB[3]['chain_gpu'](x.cuda(), w.cuda(), policy)
            for a, b in zip(actual, (loss, dx, dw)):
                torch.testing.assert_close(a.cpu().double(), b.detach(), rtol=2e-5, atol=2e-6)

    def test_p4_against_cpu_double(self):
        torch.manual_seed(7)
        q, k, v = torch.randn(7, 8), torch.randn(513, 8), torch.randn(513, 3)
        expected = torch.softmax(q.double() @ k.double().T / math.sqrt(8), dim=-1) @ v.double()
        for block in (1, 8, 128, 600):
            result = LAB[4]['attention_gpu'](q.cuda(), k.cuda(), v.cuda(), block)
            torch.testing.assert_close(result.cpu().double(), expected, rtol=1e-4, atol=2e-6)

    def test_p5_exact_order_and_ties(self):
        torch.manual_seed(7)
        q, db, proj = torch.randn(4, 16), torch.randn(53, 16), torch.randn(16, 8)
        projected_q = q.double() @ proj.double()
        projected_db = db.double() @ proj.double()
        distance = ((projected_q[:,None,:]-projected_db[None,:,:])**2).sum(-1)
        expected = torch.argsort(distance, dim=1, stable=True)[:, :10]
        result = LAB[5]['retrieve_gpu'](q.cuda(), db.cuda(), proj.cuda(), 10).cpu()
        self.assertTrue(torch.equal(result, expected))
        q = torch.tensor([[0., 0.]], device='cuda')
        db = torch.tensor([[1., 0.], [-1., 0.], [0., 1.]], device='cuda')
        proj = torch.eye(2, device='cuda')
        self.assertEqual(LAB[5]['retrieve_gpu'](q, db, proj, 3).cpu().tolist(), [[0, 1, 2]])


if __name__ == '__main__':
    unittest.main()
