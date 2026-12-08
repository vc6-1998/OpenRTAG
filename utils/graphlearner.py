import torch.nn as nn

from utils.encoder import AttentiveEncoder
from utils.metric import WeightedCosine
from utils.transform import KNN, NonLinear

class GraphLearner(nn.Module):
    '''
    Base Graph Learner to learn new structure from features.
    Abstracts the learning procedure: Encoder -> Metric -> Postprocess.
    '''
    def __init__(self, encoder=None, metric=None, postprocess=None):
        super(GraphLearner, self).__init__()
        self.encoder = encoder if encoder else lambda x, adj: x
        self.metric = metric if metric else lambda x: x @ x.T
        self.postprocess = postprocess if postprocess else []

    def forward(self, x, input_adj=None):
        # 1. Encode
        x = self.encoder(x, input_adj)
        # 2. Metric Learning (Similarity)
        adj = self.metric(x)
        # 3. Post-processing (KNN, Activation, etc.)
        for p in self.postprocess:
            adj = p(adj=adj)
        return adj

class AttLearner(GraphLearner):
    '''
    Attentive Graph Learner (No DGL version).
    '''
    def __init__(self, n_layers, isize, k, i, sparse, act):
        # Initialize Components from utils
        encoder = AttentiveEncoder(n_layers, isize, f"F.{act}")
        metric = WeightedCosine(isize, 1, False)
        knn_op = KNN(k + 1, sparse_out=False) # Force dense output
        non_linear = NonLinear('relu', i)
        
        postprocess = [knn_op, non_linear]

        super(AttLearner, self).__init__(encoder, metric, postprocess)
        self.k = k
        # sparse 参数被保留以兼容接口，但内部逻辑不再使用 DGL

    def forward(self, x):
        x_enc = self.encoder(x, None)
        adj = self.metric(x_enc)
        for p in self.postprocess:
            adj = p(adj)
        return adj
