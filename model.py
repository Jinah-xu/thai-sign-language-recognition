import torch
import torch.nn as nn
import torch.nn.functional as F
from graph import Graph

class GraphConvolution(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.kernel_size = kernel_size
        self.conv = nn.Conv2d(in_channels, out_channels * kernel_size, kernel_size=1)

    def forward(self, x, A):
        N, C, T, V = x.size()
        x = self.conv(x)
        x = x.view(N, self.kernel_size, -1, T, V)
        x = torch.einsum('nkctv,kvw->nctw', (x, A))
        return x.contiguous()

class STGCNBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, dropout=0):
        super().__init__()
        self.gcn = GraphConvolution(in_channels, out_channels, kernel_size)
        self.tcn = nn.Sequential(
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
            nn.Conv2d(out_channels, out_channels, (9, 1), (stride, 1), padding=(4, 0)),
            nn.BatchNorm2d(out_channels),
            nn.Dropout(dropout, inplace=True),
        )
        self.relu = nn.ReLU()

    def forward(self, x, A):
        x = self.gcn(x, A)
        x = self.tcn(x)
        return self.relu(x)

class STGCN(nn.Module):
    def __init__(self, num_classes, in_channels, edge_strategy='uniform', dropout=0.5):
        super().__init__()
        self.graph = Graph(edge_strategy)
        self.register_buffer('A', torch.tensor(self.graph.A, dtype=torch.float32, requires_grad=False))
        
        self.layer1 = STGCNBlock(in_channels, 64, self.A.size(0), dropout=dropout)
        self.layer2 = STGCNBlock(64, 64, self.A.size(0), dropout=dropout)
        self.layer3 = STGCNBlock(64, 128, self.A.size(0), stride=2, dropout=dropout)
        self.layer4 = STGCNBlock(128, 256, self.A.size(0), stride=2, dropout=dropout)
        
        self.fc = nn.Linear(256, num_classes)

    def forward(self, x):
        N, T, VC = x.size()
        C = 3
        
        x = x.view(N, T, V, C).permute(0, 3, 1, 2).contiguous()
        
        x = self.layer1(x, self.A)
        x = self.layer2(x, self.A)
        x = self.layer3(x, self.A)
        x = self.layer4(x, self.A)
        
        x = F.avg_pool2d(x, x.size()[2:])
        x = x.view(N, -1)
        x = self.fc(x)
        return x