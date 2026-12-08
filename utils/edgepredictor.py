import torch.nn as nn

class EdgePredictor(nn.Module):
    def __init__(self, embedding_dim, hidden_dim):
        super(EdgePredictor, self).__init__()
        self.fc1 = nn.Linear(embedding_dim * 2, hidden_dim)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dim, 1)
        self.sigmoid = nn.Sigmoid()
    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        x = self.sigmoid(x)
        return x

class EdgeFinetune(nn.Module):
    def __init__(self, embedding_dim):
        super(EdgeFinetune, self).__init__()
        self.lin = nn.Linear(embedding_dim, 1)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        x = self.lin(x)
        x = self.sigmoid(x)
        return x