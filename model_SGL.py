from functools import partial
from torch_geometric.nn.conv.gcn_conv import gcn_norm
from inspect import signature
from torch.utils.checkpoint import checkpoint
from torch.nn.parameter import Parameter
import torch
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, ChebConv, GATConv
from torch_geometric.utils import dropout_adj, negative_sampling, remove_self_loops, add_self_loops
import torch.nn as nn
import math
from torch_geometric.typing import Adj, OptTensor, PairTensor


# PyTorch 1.7 only provides the reentrant checkpoint implementation.
_CHECKPOINT_ARGS = ({"use_reentrant": False}
                    if "use_reentrant" in signature(checkpoint).parameters else {})


def _exp_sum(rows, bank, tau):
    return (rows.mm(bank.t()) / tau).exp().sum(dim=1)


def _partition(rows, bank, tau, block_size):
    # Backward recomputes each block instead of retaining all N x N scores.
    if len(rows) <= block_size or not torch.is_grad_enabled():
        if len(rows) <= block_size:
            return _exp_sum(rows, bank, tau)
        return torch.cat([_exp_sum(block, bank, tau) for block in rows.split(block_size)])
    return torch.cat([
        checkpoint(partial(_exp_sum, tau=tau), block, bank, preserve_rng_state=False, **_CHECKPOINT_ARGS)
        for block in rows.split(block_size)
    ])


def _cross_sums(rows, bank, tau):
    scores = (rows.mm(bank.t()) / tau).exp()
    return scores.sum(1), scores.sum(0)


def _cross_partition(a, b, tau, size):
    # The reverse direction uses the same matrix transposed.
    if len(a) <= size:
        return _cross_sums(a, b, tau)
    rows, columns = [], []
    for block in a.split(size):
        if torch.is_grad_enabled() and (a.requires_grad or b.requires_grad):
            r, c = checkpoint(partial(_cross_sums, tau=tau), block, b,
                              preserve_rng_state=False, **_CHECKPOINT_ARGS)
        else:
            r, c = _cross_sums(block, b, tau)
        rows.append(r)
        columns.append(c)
    return torch.cat(rows), torch.stack(columns).sum(0)


class SGL(torch.nn.Module):
    def __init__(self, data, model_used, input_dim: int, hidden_dim: int, output_dim: int, drop_p: float = 0.5, drop_edge_p: float = 0.5, tau: float = 0.5, pe1: float = 0.5, pe2: float = 0.5,
                 pf1: float = 0., pf2: float = 0., block_size: int = 1024):

        super(SGL, self).__init__()

        if block_size < 1:
            raise ValueError("block_size must be positive")
        self.block_size = block_size
        self.drop_p = drop_p
        self.drop_edge_p = drop_edge_p
        self.tau = tau
        self.pe1 = pe1
        self.pe2 = pe2
        self.pf1 = pf1
        self.pf2 = pf2
        self.model = model_used

        if self.model=='ChebConv' or self.model == 'EMOGI':
            self.conv1 = ChebConv(input_dim, hidden_dim, K=2, normalization='sym')
            self.conv2 = ChebConv(hidden_dim, output_dim, K=2, normalization='sym')
            self.conv3 = ChebConv(output_dim, 1, K=2, normalization='sym')


        elif self.model=='GAT':
            self.add_self_loops = True
            self.conv1 = GATConv(input_dim, hidden_dim, heads=3, concat=False, negative_slope=0.01, dropout=0.2, add_self_loops = self.add_self_loops)
            self.conv2 = GATConv(hidden_dim, output_dim, heads=3, concat=False, negative_slope=0.01, dropout=0.2,
                                add_self_loops= self.add_self_loops)
            self.conv3 = GATConv(output_dim, 1, heads=3, concat=False, negative_slope=0.01, dropout=0.2,
                                 add_self_loops= self.add_self_loops)


        elif self.model == 'GCN':
            self.add_self_loops = True
            self.conv1 = GCNConv(input_dim, hidden_dim, add_self_loops=self.add_self_loops)
            self.conv2 = GCNConv(hidden_dim, output_dim, add_self_loops=self.add_self_loops)
            self.conv3 = GCNConv(output_dim, 1, add_self_loops=self.add_self_loops)


        elif self.model == 'MTGCL':
            self.add_self_loops = False
            self.conv1 = GCNConv(input_dim, hidden_dim, add_self_loops=False, normalize=False)
            self.conv2 = GCNConv(2*hidden_dim, output_dim, add_self_loops=False, normalize=False)
            self.conv3 = GCNConv(output_dim, 1, add_self_loops=False, normalize=False)

            self.fc = torch.nn.Linear(input_dim, hidden_dim)
            self.fc1 = torch.nn.Linear(2 * hidden_dim, output_dim)
            self.fc2 = torch.nn.Linear(output_dim, 1)

            self.fc3 = torch.nn.Linear(output_dim, 2 * output_dim)
            self.fc4 = torch.nn.Linear(2 * output_dim, output_dim)

        elif self.model == 'MLP':
            self.fc = torch.nn.Linear(input_dim, hidden_dim)
            self.fc1 = torch.nn.Linear(hidden_dim, output_dim)
            self.fc2 = torch.nn.Linear(output_dim, 1)

        elif self.model == 'MTGCN':

            self.conv1 = ChebConv(input_dim, hidden_dim, K=2, normalization='sym')
            self.conv2 = ChebConv(hidden_dim, output_dim, K=2, normalization='sym')
            self.conv3 = ChebConv(output_dim, 1, K=2, normalization='sym')

            self.lin1 = torch.nn.Linear(input_dim, output_dim)
            self.lin2 = torch.nn.Linear(input_dim, output_dim)

            self.c1 = torch.nn.Parameter(torch.Tensor([0.5]))
            self.c2 = torch.nn.Parameter(torch.Tensor([0.5]))


    def forward(self, data):

        if self.model == 'MTGCL':

            pre, _ = self.gcn_mlp(data, self.drop_edge_p, self.drop_p)

        elif self.model == 'MLP':

            pre, _ = self.mlp(data, self.drop_edge_p, self.drop_p)
        else:
            pre, _ = self.gcn(data, self.drop_edge_p, self.drop_p)

        return pre
    def sgcl_loss(self, data, train_mask, p_train, groups=None):
        z1 = self._encode(data, self.pe1, self.pf1)

        z2 = self._encode(data, self.pe2, self.pf2)
        z1 = torch.relu(self.fc3(z1))
        z1 = self.fc4(z1)

        z2 = torch.relu(self.fc3(z2))
        z2 = self.fc4(z2)

        if groups is None:
            groups = self.prepare_groups(train_mask, p_train, z1.size(0), z1.device)
        z1, z2 = F.normalize(z1), F.normalize(z2)
        cross12, cross21 = _cross_partition(z1, z2, self.tau, getattr(self, 'block_size', 1024))
        l1 = self._direction(z1, z2, groups, cross12)
        l2 = self._direction(z2, z1, groups, cross21)
        return ((l1 + l2) * 0.5).mean()

    def _encode(self, data, p_edge, p_features, predict=False):
        edge_index, _ = dropout_adj(data.edge_list, p=p_edge,
                                        force_undirected=True,
                                        num_nodes=data.x.shape[0],
                                        training=self.training)


        x = F.dropout(data.x[:, :], p=p_features, training=self.training)

        # Reuse normalization only within this sampled graph. Older serialized
        # modules have normalize=True and still normalize inside each layer.
        weight = None
        if not self.conv1.normalize:
            edge_index, weight = gcn_norm(edge_index, num_nodes=x.size(0),
                                          add_self_loops=False, dtype=x.dtype)
        x1 = torch.relu(self.fc(x))
        x2 = torch.relu(self.conv1(x, edge_index, weight))
        x3 = torch.cat((x1, x2), 1)
        x4 = F.dropout(x3, p=p_features, training=self.training)

        x5 = torch.relu(self.fc1(x4))
        x6 = torch.relu(self.conv2(x4, edge_index, weight))
        x7 = x5 + x6
        x8 = F.dropout(x7, p=p_features, training=self.training)

        # Keep the last dropout above to preserve the original RNG stream.
        if not predict:
            return x7
        x9 = self.fc2(x8)
        x10 = self.conv3(x8, edge_index, weight)
        pre = x9 + x10

        return pre, x7

    def gcn_mlp(self, data, p_edge, p_features):
        return self._encode(data, p_edge, p_features, predict=True)

    def mlp(self,  data, p_edge, p_features):

        x = F.dropout(data.x, p=p_features, training=self.training)
        #x=data.x
        x_1 = torch.relu(self.fc(x))


        x_1 = F.dropout(x_1, p=p_features, training=self.training)

        x_1 = torch.relu(self.fc1(x_1))
        x_2 = F.dropout(x_1, p=p_features, training=self.training)

        pre = self.fc2(x_2)

        return pre, 0

    def gcn(self,  data, p_edge, p_features):
        #gcn

        x = F.dropout(data.x, p=p_features, training=self.training)
        edge_index = data.edge_list
        x_1 = torch.relu(self.conv1(x, edge_index))
        #x_1 = torch.relu(self.fc(x) + self.conv1(x, edge_index, edge_weight))

        x_1 = F.dropout(x_1, p=p_features, training=self.training)

        #x_2 = torch.relu(self.fc1(x_1) + self.conv2(x_1, edge_index, edge_weight))
        x_2 = torch.relu(self.conv2(x_1, edge_index))

        x_3 = F.dropout(x_2, p=p_features, training=self.training)
        pre = self.conv3(x_3, edge_index)
        #pre = self.fc2(x_3) + self.conv3(x_3, edge_index, edge_weight)

        return pre, x_2

    def sim(self, z1, z2):
        z1 = F.normalize(z1)
        z2 = F.normalize(z2)
        return torch.mm(z1, z2.t())

    def semi_loss_sgcl(self, z1, z2, data, train_mask, p_train):
        groups = self.prepare_groups(train_mask, p_train, z1.size(0), z1.device)
        return self._direction(F.normalize(z1), F.normalize(z2), groups)

    @staticmethod
    def prepare_groups(train_mask, p_train, num_nodes, device):
        """Build disjoint anchor groups once per fold, independent of mask layout."""
        def vector(values):
            mask = torch.as_tensor(values, dtype=torch.bool, device=device)
            if mask.numel() != num_nodes or mask.dim() not in (1, 2) or (
                    mask.dim() == 2 and 1 not in mask.shape):
                raise ValueError("Expected one mask value per node in a vector")
            return mask.reshape(-1)

        train, pos = vector(train_mask), vector(p_train)
        if (pos & ~train).any():
            raise ValueError("Positive training nodes must belong to the training mask")
        return tuple(torch.where(mask)[0] for mask in (pos, train & ~pos, ~train))

    def _direction(self, anchor, other, groups, cross=None):
        # Old whole-model checkpoints do not have block_size.
        size = getattr(self, 'block_size', 1024)
        same = (anchor * anchor).sum(1) / self.tau
        if cross is None:
            cross = _partition(anchor, other, self.tau, size)
        denom = _partition(anchor, anchor, self.tau, size) + cross - same.exp()
        losses = []
        for idx in groups[:2]:
            if idx.numel():
                # Sum dot products via the class sum, excluding only the anchor.
                rows = anchor[idx]
                total = rows.sum(0) + other[idx].sum(0)
                score = ((rows * total).sum(1) / self.tau - same[idx]) / (2 * len(idx) - 1)
                losses.append(denom[idx].log() - score)
        idx = groups[2]
        paired = (anchor[idx] * other[idx]).sum(1) / self.tau
        losses.append(denom[idx].log() - paired)
        return torch.cat(losses)

    def MTGCN(self,  data, p_edge, p_features, pb, E):

        edge_index, _ = dropout_adj(data.edge_list, p=p_edge,
                                    force_undirected=True,
                                    num_nodes=data.x.size()[0],
                                    training=self.training)

        x0 = F.dropout(data.x[:, :], p=p_features, training=self.training)
        x = torch.relu(self.conv1(x0, edge_index))
        x = F.dropout(x, p=p_features, training=self.training)
        x1 = torch.relu(self.conv2(x, edge_index))

        x = x1 + torch.relu(self.lin1(x0))
        z = x1 + torch.relu(self.lin2(x0))

        pos_loss = -torch.log(torch.sigmoid((z[E[0]] * z[E[1]]).sum(dim=1)) + 1e-15).mean()

        neg_edge_index = negative_sampling(pb, data.x.shape[0], data.edge_list.shape[1])

        neg_loss = -torch.log(
            1 - torch.sigmoid((z[neg_edge_index[0]] * z[neg_edge_index[1]]).sum(dim=1)) + 1e-15).mean()

        r_loss = pos_loss + neg_loss

        x = F.dropout(x, p=p_features, training=self.training)
        x = self.conv3(x, edge_index)

        return x, r_loss, self.c1, self.c2