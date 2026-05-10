import torch.nn as nn
import torch.nn.functional as F


class GNNLayer(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, H, A_norm):
        agg = A_norm @ H
        out = self.linear(agg)
        return F.relu(out)


class SimpleGNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.gnn1 = GNNLayer(2, 4)
        self.gnn2 = GNNLayer(4, 2)

    def forward(self, X, A_norm):
        H = self.gnn1(X, A_norm)
        H = self.gnn2(H, A_norm)
        return H
