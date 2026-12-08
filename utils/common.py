import random
# import dgl.random
import numpy as np
import torch
from datetime import datetime, timezone, timedelta

def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    # dgl.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.enabled = False


def get_params(model):
    pp = 0
    for p in list(model.parameters()):
        nn = 1
        for s in list(p.size()):
            nn *= s
        pp += nn
    return pp

def time_str():
    t_cn = timezone(timedelta(hours=8))
    now_cn = datetime.now(t_cn)
    time_str = now_cn.strftime('%Y-%m-%d %H.%M.%S')
    return time_str

