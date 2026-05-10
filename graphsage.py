import random

import torch
import torch.nn as nn
import torch.nn.functional as F


def sample_neighbors(node, sample_size, adj_list):
    neighbors = adj_list[node]
    if len(neighbors) > sample_size:
        return random.sample(neighbors, sample_size)
    return neighbors


class MeanAggregator(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, node_feats, neighbor_feats_list):
        agg_feats = []
        for neighbors in neighbor_feats_list:
            if len(neighbors) == 0:
                agg_feats.append(torch.zeros(node_feats.size(1)))
            else:
                agg_feats.append(torch.stack(neighbors, dim=0).mean(dim=0))
        return torch.stack(agg_feats, dim=0)


class GraphSAGELayer(nn.Module):
    def __init__(
        self, in_feats, out_feats, sample_size, aggregator=MeanAggregator()
    ):
        super().__init__()
        self.sample_size = sample_size
        self.aggregator = aggregator
        self.linear = nn.Linear(in_feats * 2, out_feats)

    def forward(self, nodes, h, adj_list):
        self_feats = h[nodes]

        neighbor_feats_list = []
        for node in nodes:
            sampled = sample_neighbors(node, self.sample_size, adj_list)
            neighbor_feats_list.append([h[n] for n in sampled])

        agg_feats = self.aggregator(self_feats, neighbor_feats_list)

        combined = torch.cat([self_feats, agg_feats], dim=1)

        out = self.linear(combined)
        out = F.relu(out)
        out = F.normalize(out, p=2, dim=1)

        return out


class GraphSAGE(nn.Module):
    def __init__(self, in_feats, hidden_feats, out_feats, sample_sizes):
        super().__init__()
        self.layer1 = GraphSAGELayer(in_feats, hidden_feats, sample_sizes[0])
        self.layer2 = GraphSAGELayer(hidden_feats, out_feats, sample_sizes[1])

    def forward(self, nodes, X, adj_list):
        h = self.layer1(nodes, X, adj_list)
        h = self.layer2(nodes, h, adj_list)
        return h
