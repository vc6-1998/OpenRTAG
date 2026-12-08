import torch
import torch.nn as nn
import torch.nn.functional as F


class AttentiveLayer(nn.Module):

    def __init__(self, d):
        super(AttentiveLayer, self).__init__()
        self.w = nn.Parameter(torch.ones(d))

    def forward(self, x):
        return x @ torch.diag(self.w)


class AttentiveEncoder(nn.Module):
    '''
    Attentive encoder used in `"Towards Unsupervised Deep Graph Structure Learning" <https://arxiv.org/abs/2201.06367>`_ paper.

    Parameters
    ----------
    n_layers : int
        Number of layers.
    d : int
        Dimensions of input features.
    activation: str
        Specify the activation function used.
    '''

    def __init__(self, n_layers, d, activation='F.relu'):
        super(AttentiveEncoder, self).__init__()
        self.layers = nn.ModuleList()
        for _ in range(n_layers):
            self.layers.append(AttentiveLayer(d))
        self.activation = eval(activation)

    def forward(self, x, adj=None):
        '''
        Parameters
        ----------
        x : torch.tensor
            Input features.

        Returns
        -------
        x : torch.tensor
            Encoded features.
        '''
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i != (len(self.layers) - 1):
                x = self.activation(x)
        return x


class GCNEncoder(nn.Module):
    '''
    GCN encoder.

    Parameters
    ----------
    nfeat : int
        Dimensions of input features.
    nhid : int
        Dimensions of hidden representations.
    nclass : int
        Dimensions of output representations.
    n_layers : int
        Number of layers.
    dropout : float
        Dropout rate.
    input_dropout : float
        Dropout rate on the infut at first. Only used when `input_layer` is `True`.
    norm : str
        Specify batchnorm or layernorm. The operation won't be done if set to `None`.
    n_linear : int
        Number of linear layers in a GCN layer.
    spmm_type: int
        Specify the multiply funtion used between adj and x.
    act : str
        Specify the activation function used.
    input_layer : bool
        Whether to set a seperate linear layer for input.
    output_layer: bool
        Whether to set a seperate linear layer for output.
    weight_initializer: str
        Specify the way to initialize the weights.
    bias_initializer: str
        Specify the way to initialize the bias.
    bias : bool
        Whether to add bias to linear transform in GCN.
    '''
    def __init__(self, nfeat, nhid, nclass, n_layers=2, dropout=0.5, input_dropout=0.0, norm=None, n_linear=1,
                 spmm_type=0, act='nn.ReLU', input_layer=False, output_layer=False, weight_initializer=None,
                 bias_initializer=None, bias=True):

        super(GCNEncoder, self).__init__()

        self.nfeat = nfeat
        self.nclass = nclass
        self.n_layers = n_layers
        self.input_layer = input_layer
        self.output_layer = output_layer
        self.n_linear = n_linear
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.norm = None

        self.fc1_node_edge = nn.Linear(nfeat, nhid)
        self.fc2_node_edge = nn.Linear(nhid, nclass)
        self.reset_parameters()

    def reset_parameters(self):
        self.fc1_node_edge.reset_parameters()
        self.fc2_node_edge.reset_parameters()

    def forward(self, x, adj, return_mid=False):
        '''
        Parameters
        ----------
        x : torch.tensor
            Input features.
        adj : torch.tensor
            Input adj.
        return_mid : bool
            Whether to return hidden representations.
        Returns
        -------
        x : torch.tensor
            Encoded features.
        mid : torch.tensor
            hidden representations. Returned when `return_mid` is True.

        '''
        x = torch.mm(adj, x)
        x = self.fc1_node_edge(x)
        x = self.relu(x)
        if self.dropout:
            x = self.dropout(x)
        x = torch.mm(adj, x)
        output = self.fc2_node_edge(x)
        return output
