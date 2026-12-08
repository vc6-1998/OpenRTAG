import torch
from utils.entropy.partitionTree import PartitionTree, PartitionTreeNode

def get_community(code_tree: PartitionTree):
    node_dict = code_tree.tree_node
    root_id = code_tree.root_id
    # 动态获取最大的 ID，防止越界
    if len(node_dict) == 0:
        return [], torch.tensor([])
        
    tree_node_num = max(node_dict.keys()) + 1
    isleaf = torch.zeros(tree_node_num, dtype=torch.bool)
    
    # 1. 遍历树，标记叶子节点
    if root_id in node_dict:
        stack = [root_id]
        while stack:
            node_id = stack.pop()
            child = node_dict[node_id].children
            if child is None or len(child) == 0: # 增加 len=0 判断
                isleaf[node_id] = True
                continue
            
            # 将子节点加入栈
            child = list(child)
            for e in child[::-1]:
                stack.append(e)
    
    # 2. 向上回溯 (这一步在原始逻辑中似乎是为了修正某些非叶节点的 leaf 状态)
    # 但在简单的树结构中，上面的 DFS 已经足够。保留原逻辑以防万一。
    for current_id in range(tree_node_num):
        if current_id in node_dict and isleaf[current_id]:
            while True:
                parent_id = node_dict[current_id].parent
                if parent_id is not None and parent_id in node_dict:
                    if node_dict[parent_id].partition == node_dict[current_id].partition:
                        isleaf[parent_id] = True
                        current_id = parent_id
                        continue
                break
                
    # 3. 收集社区 (核心修复：必须有 children 才能算社区)
    community = []
    for e in node_dict.keys():
        # 只有当它不是叶子节点，且真的有子节点时，才加入
        if not isleaf[e] and node_dict[e].children is not None:
            community.append(e)
            
    return community, isleaf


def get_sedict(community: list, code_tree: PartitionTree):
    node_dict = code_tree.tree_node
    se_dict = {}
    for community_id in community:
        # [修复] 双重保险：如果 children 为空，直接跳过
        if node_dict[community_id].children is None:
            continue
            
        node_list = list(node_dict[community_id].children)
        se = torch.zeros(len(node_list))
        
        for i, e in enumerate(node_list):
            e_node = node_dict[e] # 避免变量名冲突
            
            # 防止 parent 为空
            if e_node.parent is None or e_node.parent not in node_dict:
                continue
                
            parent_vol = node_dict[e_node.parent].vol
            
            # 计算结构熵贡献
            term1 = -(e_node.g / code_tree.VOL) * torch.log2(
                torch.tensor((e_node.vol + 1) / (parent_vol + 1))
            )
            # deduct_se 是 code_tree 的方法
            term2 = code_tree.deduct_se(community_id, None)
            
            se[i] = term1 + term2
            
        se = torch.softmax(se.float(), dim=0)
        se_dict[community_id] = se
    return se_dict


def select_link(community_id: int, code_tree: PartitionTree,
                isleaf: torch.Tensor, se_dict):
    node_dict = code_tree.tree_node
    # 判空
    if node_dict[community_id].children is None:
        return []
        
    node_list = list(node_dict[community_id].children)
    
    if community_id not in se_dict:
        # 如果 se_dict 里没有这个 ID (可能上面计算跳过了)，随机选
        id1, id2 = torch.randint(0, len(node_list), (2,))
    else:
        se = se_dict[community_id]
        id1, id2 = torch.multinomial(se, num_samples=2, replacement=True)
        
    link_id1 = node_list[id1]
    link_id2 = node_list[id2]
    link_id = [link_id1, link_id2]
    return link_id


def select_leaf(node_id, code_tree: PartitionTree, isleaf: torch.Tensor,
                se_dict):
    node_dict = code_tree.tree_node
    
    # 循环直到找到叶子
    # 增加最大深度限制防止死循环
    depth = 0
    while not isleaf[node_id] and depth < 100:
        if node_dict[node_id].children is None:
            break
            
        node_list = list(node_dict[node_id].children)
        if len(node_list) == 0:
            break
            
        if len(node_list) > 1 and node_id in se_dict:
            se = se_dict[node_id]
            id = torch.multinomial(se, num_samples=1, replacement=False)
            node_id = node_list[id]
        else:
            node_id = node_list[0]
        depth += 1
        
    return (node_dict[node_id].partition)[0]


def reshape(community: list, code_tree: PartitionTree, isleaf: torch.Tensor,
            k):
    # se_dict = {} # 不需要重复定义
    edge_index = []
    node_dict = code_tree.tree_node
    
    se_dict = get_sedict(community, code_tree)

    for community_id in community:
        # [修复] 再次判空
        if node_dict[community_id].children is None:
            continue
            
        node_list = list(node_dict[community_id].children)
        if len(node_list) <= 1:
            continue
            
        prefer_edge_num = round(k * len(node_list))
        
        for i in range(prefer_edge_num):
            link_ids = select_link(community_id, code_tree, isleaf, se_dict)
            if not link_ids: continue
            
            id1, id2 = link_ids
            u = select_leaf(id1, code_tree, isleaf, se_dict)
            v = select_leaf(id2, code_tree, isleaf, se_dict)
            edge_index.append([u, v])
            
    if not edge_index:
        # 如果没有生成任何边，返回空 Tensor
        return torch.empty((2, 0), dtype=torch.long)
        
    edge_index = torch.tensor(edge_index, dtype=torch.long)
    # 对称化
    edge_index = torch.concat((edge_index, torch.flip(edge_index, dims=[1])), dim=0)
    # 去重
    edge_index = torch.unique(edge_index, dim=0)
    
    return edge_index.t()