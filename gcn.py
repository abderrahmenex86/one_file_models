import torch.nn as nn
import torch.nn.functional as F


class GCNLayer(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, H, A_norm):
        return F.relu(self.linear(A_norm @ H))


class GCN(nn.Module):
    def __init__(self):
        super().__init__()
        self.gcn1 = GCNLayer(2, 4)
        self.gcn2 = GCNLayer(4, 2)

    def forward(self, X, A_norm):
        H = self.gcn1(X, A_norm)
        H = self.gcn2(H, A_norm)
        return H
