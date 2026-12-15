"""Compare optimized SGCL against small dense reference calculations."""
import unittest
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from model_SGL import SGL, _cross_partition


def dense(a, b, train, pos, tau):
    a, b = F.normalize(a), F.normalize(b)
    aa, ab = a.mm(a.t()) / tau, a.mm(b.t()) / tau
    den = aa.exp().sum(1) + ab.exp().sum(1) - aa.diag().exp()
    losses = []
    pos = pos.flatten()
    for mask in (pos, train & ~pos):
        ids = torch.where(mask)[0]
        within = aa[ids][:, ids]
        cross = ab[ids][:, ids]
        score = (within.sum(1) + cross.sum(1) - within.diag()) / (2 * len(ids) - 1)
        losses.append(den[ids].log() - score)
    losses.append((den.log() - ab.diag())[~train])
    return torch.cat(losses)


class ContrastiveTest(unittest.TestCase):
    def test_shared_cross_partition(self):
        for size in (4, 12):
            a, b = [torch.randn(11, 5, dtype=torch.double, requires_grad=True)
                    for _ in range(2)]
            x, y = _cross_partition(a, b, 0.7, size)
            ref = (a.mm(b.t()) / 0.7).exp().sum(1) + (b.mm(a.t()) / 0.7).exp().sum(1)
            self.assertTrue(torch.allclose(x + y, ref))
            ((x + y) ** 2).sum().backward()
            for t, g in zip((a, b), torch.autograd.grad(ref.square().sum(), (a, b))):
                self.assertTrue(torch.allclose(t.grad, g))

    def test_normalization_per_view(self):
        torch.manual_seed(123)
        model = SGL(None, 'MTGCL', 3, 5, 4).eval()
        layers = (model.conv1, model.conv2, model.conv3)
        x = torch.randn(5, 3)
        for edges in ([[0, 1, 1, 2], [1, 0, 2, 1]], [[2, 4], [4, 2]]):
            data = SimpleNamespace(x=x, edge_list=torch.tensor(edges))
            for layer in layers:
                layer.normalize = True
            expected = model(data)
            for layer in layers:
                layer.normalize = False
            self.assertTrue(torch.allclose(model(data), expected, atol=1e-6))

    def test_node_ids(self):
        train = torch.tensor([0, 1, 1, 1, 0, 1, 1, 0])
        pos = torch.tensor([0, 1, 0, 0, 0, 1, 0, 0])
        for t in (train, train[:, None], train[None, :]):
            for p in (pos, pos[:, None], pos[None, :]):
                groups = SGL.prepare_groups(t, p, 8, 'cpu')
                self.assertEqual([x.tolist() for x in groups], [[1, 5], [2, 3, 6], [0, 4, 7]])

    def test_invalid_masks(self):
        for pos in ([1, 1], [1], [[1, 0], [0, 0]]):
            with self.assertRaises(ValueError):
                SGL.prepare_groups([1, 0], pos, 2, 'cpu')

    def test_loss_and_gradients(self):
        torch.manual_seed(42)
        train = torch.arange(11) < 7
        pos = torch.arange(11) < 3
        for mask in (pos, pos[:, None], pos[None, :], torch.zeros_like(train), train):
            for block in (3, 20):
                model = SGL(None, 'MTGCL', 4, 4, 4, tau=0.6, block_size=block)
                a, b = [torch.randn(11, 4, dtype=torch.double, requires_grad=True)
                        for _ in range(2)]
                expected = dense(a, b, train, mask, model.tau)
                actual = model.semi_loss_sgcl(a, b, None, train.numpy(), mask.numpy())
                self.assertTrue(torch.allclose(actual, expected, atol=1e-10, rtol=1e-10))
                actual.sum().backward()
                grads = torch.autograd.grad(expected.sum(), (a, b))
                for x, ref in zip((a, b), grads):
                    self.assertTrue(torch.allclose(x.grad, ref, atol=1e-10, rtol=1e-10))


if __name__ == '__main__':
    unittest.main()
