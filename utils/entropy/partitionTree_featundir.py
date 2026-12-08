import math
import heapq
import copy
import numpy as np
import numba as nb
import networkx as nx
import matplotlib.pyplot as plt
import torch

def get_id():
    i = 0
    while True:
        yield i
        i += 1


def get_graph_parse(adj_matrix):
    g_num_nodes = adj_matrix.shape[0]  # num of nodes
    adj_table = {}
    VOL = 0  # Graph's degree
    node_vol = []
    for i in range(g_num_nodes):
        n_v = 0
        adj = set()
        for j in range(g_num_nodes):
            # use din for undirected graph
            if adj_matrix[i,j] != 0:
                n_v += adj_matrix[i,j]
                VOL += adj_matrix[i,j]
                adj.add(j)
        adj_table[i] = adj  # node i's neighbors ID
        node_vol.append(n_v)  # every nodes' in_degree
    return g_num_nodes, VOL, node_vol, adj_table


@nb.jit(nopython=True)
def cut_volume(adj_matrix, p1, p2):
    c12 = 0
    for i in range(len(p1)):
        for j in range(len(p2)):
            c = adj_matrix[p1[i], p2[j]]
            if c != 0:
                c12 += c
    return c12


def LayerFirst(node_dict,start_id):
    stack = [start_id]
    while len(stack) != 0:
        node_id = stack.pop(0)
        yield node_id
        if node_dict[node_id].children:
            for c_id in node_dict[node_id].children:
                stack.append(c_id)


def merge(new_ID, id1, id2, cut_v, node_dict):
    # assert (len(cut_v_s) == 2)
    new_partition = node_dict[id1].partition + node_dict[id2].partition
    v = node_dict[id1].vol + node_dict[id2].vol
    g = node_dict[id1].g + node_dict[id2].g - 2 * cut_v
    # g = node_dict[id1].g + node_dict[id2].g - (cut_v_s[0] + cut_v_s[1])
    x = (node_dict[id1].x + node_dict[id2].x) / 2
    x_p = node_dict[id1].x_p
    child_h = max(node_dict[id1].child_h, node_dict[id2].child_h) + 1
    new_node = PartitionTreeNode(ID=new_ID,partition=new_partition,children={id1,id2}, g=g, vol=v,
                                 x=x, x_p=x_p, child_h=child_h, child_cut=cut_v)
    node_dict[id1].parent = new_ID
    node_dict[id2].parent = new_ID
    node_dict[new_ID] = new_node


def compressNode(node_dict, node_id, parent_id):
    p_child_h = node_dict[parent_id].child_h
    node_children = node_dict[node_id].children
    # cut_left/right
    node_dict[parent_id].child_cut += node_dict[node_id].child_cut
    node_dict[parent_id].children.remove(node_id)
    node_dict[parent_id].children = node_dict[parent_id].children.union(node_children)
    x_p = node_dict[parent_id].x

    for c in node_children:
        node_dict[c].parent = parent_id
        node_dict[c].x_p = x_p
    com_node_child_h = node_dict[node_id].child_h
    node_dict.pop(node_id)

    if (p_child_h - com_node_child_h) == 1:
        while True:
            max_child_h = max([node_dict[f_c].child_h for f_c in node_dict[parent_id].children])
            if node_dict[parent_id].child_h == (max_child_h + 1):
                break
            node_dict[parent_id].child_h = max_child_h + 1
            parent_id = node_dict[parent_id].parent
            if parent_id is None:
                break


def child_tree_deepth(node_dict, nid):
    node = node_dict[nid]
    deepth = 0
    while node.parent is not None:
        node = node_dict[node.parent]
        deepth+=1
    deepth += node_dict[nid].child_h
    return deepth

@nb.jit(nopython=True)
def cal_pcc_neg(x1, x2):
    n = len(x1)
    mean_x1 = np.mean(x1)
    var_x1 = np.var(x1)
    mean_x2 = np.mean(x2)
    var_x2 = np.var(x2)
    norm_x1 = (x1 - mean_x1) / (np.sqrt(var_x1 * n))
    norm_x2 = (x2 - mean_x2) / (np.sqrt(var_x2 * n))
    pcc = np.dot(norm_x1, norm_x2)
    pcc = (-pcc + 1) / 2
    # pcc = -np.log2((pcc + 1)/2)
    return pcc

@nb.jit(nopython=True)
def cal_pcc_pos(x1, x2):
    n = len(x1)
    mean_x1 = np.mean(x1)
    var_x1 = np.var(x1)
    mean_x2 = np.mean(x2)
    var_x2 = np.var(x2)
    norm_x1 = (x1 - mean_x1) / (np.sqrt(var_x1 * n))
    norm_x2 = (x2 - mean_x2) / (np.sqrt(var_x2 * n))
    pcc = np.dot(norm_x1, norm_x2)
    # pcc = (pcc + 1) / 2
    pcc = -np.log2((-pcc + 1)/2)
    return pcc

def CompressDelta(node1, p_node):
    a = node1.child_cut
    v1 = node1.vol + 1
    v2 = p_node.vol + 1
    return a * math.log2(v2/v1)

def CompressFeatDelta(node_dict, node1, p_node):
    x_1 = node1.x
    x_p = p_node.x
    delta = -cal_pcc_neg(x_1, x_p)
    for id in node1.children:
        x_ch = node_dict[id].x
        delta = delta - cal_pcc_neg(x_ch, x_1) + cal_pcc_neg(x_ch, x_p)
    return delta

def CombineDelta(node1, node2, cut_v, g_vol):
    # assert (len(cut_v_s) == 2)
    v1 = node1.vol + 1
    v2 = node2.vol + 1
    g1 = node1.g + 1
    g2 = node2.g + 1
    v12 = v1 + v2
    # return ((v1 - g1) * math.log2(v12/v1) + (v2 - g2) * math.log2(v12/v2) - (cut_v_s[0] + cut_v_s[1]) * math.log2(g_vol/v12)) / g_vol
    return ((v1 - g1) * math.log2(v12/v1) + (v2 - g2) * math.log2(v12/v2) - 2 * cut_v * math.log2(g_vol/v12)) / g_vol

def CombineFeatDelta(node1, node2):
    x1 = node1.x
    x2 = node2.x
    x_p_old = node1.x_p
    x_p_new = (x1 + x2) / 2
    delta = - cal_pcc_neg(x1, x_p_old) - cal_pcc_neg(x2, x_p_old) + \
            cal_pcc_neg(x_p_new, x_p_old) + cal_pcc_neg(x1, x_p_new) + cal_pcc_neg(x2, x_p_new)
    return delta

class PartitionTreeNode():
    def __init__(self, ID, partition, vol, g, x, x_p, children:set=None, parent=None, child_h=0, child_cut=0):
        self.ID = ID
        self.partition = partition
        self.parent = parent
        self.children = children
        self.vol = vol
        self.g = g
        self.x = x
        self.x_p = x_p

        self.merged = False
        self.child_h = child_h  # 不包括该节点的子树高度

        # 由该算法贪心生成的树，一定是二叉树
        self.child_cut = child_cut
    def __str__(self):
        return "{" + "{}:{}".format(self.__class__.__name__, self.gatherAttrs()) + "}"

    def gatherAttrs(self):
        return ",".join("{}={}"
                        .format(k, getattr(self, k))
                        for k in self.__dict__.keys())


class PartitionTreeUndir():
    def __init__(self, adj_matrix, emb_matrix, alpha, beta):
        self.adj_matrix = adj_matrix
        self.emb_matrix = emb_matrix
        self.alpha = alpha
        self.beta = beta
        self.tree_node = {}  # dict of PartitionTreeNodes
        self.g_num_nodes, self.VOL, self.node_vol, self.adj_table = get_graph_parse(adj_matrix)
        self.id_g = get_id()
        self.leaves = []
        self.com_x = emb_matrix[0] - emb_matrix[0]
        self.build_leaves()

    # 最初的叶子节点
    def build_leaves(self):
        self.x_root = np.mean(self.emb_matrix, axis=0)
        for vertex in range(self.g_num_nodes):
            ID = next(self.id_g)
            v = self.node_vol[vertex]
            leaf_node = PartitionTreeNode(ID=ID, partition=[vertex], g=v, vol=v, x=self.emb_matrix[vertex], x_p=self.x_root)
            self.tree_node[ID] = leaf_node
            self.leaves.append(ID)

    # 计算整个树的ent
    def entropy(self, node_dict=None):
        if node_dict is None:
            node_dict = self.tree_node
        ent = 0
        for node_id, node in node_dict.items():
            if node.parent is not None:
                node_p = node_dict[node.parent]
                node_vol = node.vol + 1
                node_g = node.g
                node_p_vol = node_p.vol + 1
                # 结构熵标准的定义公式
                ent += - (node_g / self.VOL) * torch.log2(node_vol/node_p_vol)
        return ent

    def __build_k_tree(self, g_vol, nodes_dict:dict, k=None):
        min_heap = []  # 小根堆
        cmp_heap = []
        # 注意深拷贝问题，如果直接赋值，nodes_dict的改变也会影响到nodes_ids
        nodes_ids = copy.deepcopy(list(nodes_dict.keys()))
        # nodes_ids = nodes_dict.keys() 错误写法
        # print("original nodes_ids=", nodes_ids)
        new_id = None
        se_list = []
        feat_list = []
        for i in nodes_ids:
            for j in self.adj_table[i]:
                if j > i:
                    n1 = nodes_dict[i]
                    n2 = nodes_dict[j]
                    cut_v_s = []  # 一个list，第一个位置存放p1到p2的cut，第二个位置存放p2到p1的cut
                    if len(n1.partition) == 1 and len(n2.partition) == 1:
                        # cut_v_s.append(self.adj_matrix[n1.partition[0],n2.partition[0]])
                        # cut_v_s.append(self.adj_matrix[n2.partition[0],n1.partition[0]])
                        cut_v = self.adj_matrix[n1.partition[0],n2.partition[0]]
                    else:
                        # cut_v_s = cut_volume(self.adj_matrix,p1 = np.array(n1.partition),p2=np.array(n2.partition))
                        cut_v = cut_volume(self.adj_matrix,p1 = np.array(n1.partition),p2=np.array(n2.partition))
                    # deltase = CombineDelta(nodes_dict[i], nodes_dict[j], cut_v_s, g_vol)
                    # se_list.append(deltase)
                    # deltafeat = CombineFeatDelta(nodes_dict[i], nodes_dict[j])
                    # feat_list.append(deltafeat)
                    # diff = deltase + self.alpha * deltafeat
                    diff = CombineDelta(nodes_dict[i], nodes_dict[j], cut_v, g_vol) + \
                           self.alpha * CombineFeatDelta(nodes_dict[i], nodes_dict[j])
                    # diff = CombineFeatDelta(nodes_dict[i], nodes_dict[j])
                    heapq.heappush(min_heap, (diff, i, j, cut_v)) # 把所有的合并结果的结果熵都存在小根堆里
        # print(np.mean(se_list))
        # print(np.mean(feat_list))
        # 11-13 bug
        # 合并叶子节点，直到所有都合并，类似于霍夫曼编码过程
        unmerged_count = len(nodes_ids)
        while unmerged_count > 1:
            if len(min_heap) == 0:
                break
            diff, id1, id2, cut_v = heapq.heappop(min_heap)
            if nodes_dict[id1].merged or nodes_dict[id2].merged:
                continue
            nodes_dict[id1].merged = True
            nodes_dict[id2].merged = True
            new_id = next(self.id_g)
            # 可变对象，函数是以引用形式，merge函数会影响nodes_dict的值
            merge(new_id, id1, id2, cut_v, nodes_dict)
            # 邻接节点，双向的操作 (有向图是否也双向操作?)
            self.adj_table[new_id] = self.adj_table[id1].union(self.adj_table[id2])
            for i in self.adj_table[new_id]:
                self.adj_table[i].add(new_id)
            # compress delta
            if nodes_dict[id1].child_h > 0:
                # sedelta = CompressDelta(nodes_dict[id1],nodes_dict[new_id])
                # se_list.append(sedelta)
                # featdelta = CompressFeatDelta(nodes_dict, nodes_dict[id1], nodes_dict[new_id])
                # feat_list.append(featdelta)
                # copd = sedelta + self.beta * featdelta
                copd = CompressDelta(nodes_dict[id1],nodes_dict[new_id]) + \
                       self.beta * CompressFeatDelta(nodes_dict, nodes_dict[id1], nodes_dict[new_id])
                heapq.heappush(cmp_heap, [copd, id1, new_id])
            if nodes_dict[id2].child_h > 0:
                # sedelta = CompressDelta(nodes_dict[id1], nodes_dict[new_id])
                # se_list.append(sedelta)
                # featdelta = CompressFeatDelta(nodes_dict, nodes_dict[id2], nodes_dict[new_id])
                # feat_list.append(featdelta)
                # copd = sedelta + self.beta * featdelta
                copd = CompressDelta(nodes_dict[id2], nodes_dict[new_id]) + \
                       self.beta * CompressFeatDelta(nodes_dict, nodes_dict[id2], nodes_dict[new_id])
                heapq.heappush(cmp_heap, [copd, id2, new_id])
            unmerged_count -= 1

            # 把新的节点与其他节点合并的结构熵变化也加入到小根堆中
            for ID in self.adj_table[new_id]:
                if not nodes_dict[ID].merged:
                    n1 = nodes_dict[ID]
                    n2 = nodes_dict[new_id]
                    cut_v = cut_volume(self.adj_matrix, np.array(n1.partition), np.array(n2.partition))
                    new_diff = CombineDelta(nodes_dict[ID], nodes_dict[new_id], cut_v, g_vol) + \
                               self.alpha * CombineFeatDelta(nodes_dict[ID], nodes_dict[new_id])
                    heapq.heappush(min_heap, (new_diff, ID, new_id, cut_v))
        root = new_id
        # print(np.mean(se_list))
        # print(np.mean(feat_list))

        # print(unmerged_count)
        if unmerged_count > 1:
            # combine solitary node
            # print('processing solitary node')
            assert len(min_heap) == 0
            unmerged_nodes = {i for i, j in nodes_dict.items() if not j.merged}
            new_child_h = max([nodes_dict[i].child_h for i in unmerged_nodes]) + 1

            new_id = next(self.id_g)
            # print("nodes_ids ", nodes_ids)
            # print("list(nodes_ids)",list(nodes_ids))
            x = self.com_x
            for i in unmerged_nodes:
                x += nodes_dict[i].x
            x = x / len(unmerged_nodes)
            new_node = PartitionTreeNode(ID=new_id, partition=list(nodes_ids), children=unmerged_nodes,
                                         vol=g_vol, g=0, x=x, x_p=self.x_root, child_h=new_child_h)
            nodes_dict[new_id] = new_node

            for i in unmerged_nodes:
                nodes_dict[i].merged = True
                nodes_dict[i].parent = new_id
                if nodes_dict[i].child_h > 0:
                    copd = CompressDelta(nodes_dict[i], nodes_dict[new_id]) + \
                           self.beta * CompressFeatDelta(nodes_dict, nodes_dict[i], nodes_dict[new_id])
                    heapq.heappush(cmp_heap, [copd, i, new_id])
            root = new_id

        if k is not None:
            while nodes_dict[root].child_h > k:
                diff, node_id, p_id = heapq.heappop(cmp_heap)
                if child_tree_deepth(nodes_dict, node_id) <= k:
                    continue
                children = nodes_dict[node_id].children
                compressNode(nodes_dict, node_id, p_id)
                if nodes_dict[root].child_h == k:
                    break
                for e in cmp_heap:
                    if e[1] == p_id:
                        if child_tree_deepth(nodes_dict, p_id) > k:
                            e[0] = CompressDelta(nodes_dict[e[1]], nodes_dict[e[2]]) + \
                                   self.beta * CompressFeatDelta(nodes_dict, nodes_dict[e[1]], nodes_dict[e[2]])
                    if e[1] in children:
                        if nodes_dict[e[1]].child_h == 0:
                            continue
                        if child_tree_deepth(nodes_dict, e[1]) > k:
                            e[2] = p_id
                            e[0] = CompressDelta(nodes_dict[e[1]], nodes_dict[p_id]) + \
                                   self.beta * CompressFeatDelta(nodes_dict, nodes_dict[e[1]], nodes_dict[p_id])
                heapq.heapify(cmp_heap)
        return root

    def build_coding_tree(self, k=2, mode='v1'):
        if k == 1:
            return
        # print(k)
        if mode == 'v1' or k is None:
            self.root_id = self.__build_k_tree(self.VOL, self.tree_node, k=k)
        # elif mode == 'v2':
        #     self.root_id = self.__build_k_tree(self.VOL, self.tree_node, k=2)
        #     self.check_balance(self.tree_node,self.root_id)
        #
        #     if self.tree_node[self.root_id].child_h < 2:
        #         self.tree_node[self.root_id].child_h = 2
        #
        #     flag = 0
        #     while self.tree_node[self.root_id].child_h < k:
        #
        #         if flag == 0:
        #             leaf_up_delta, id_mapping, leaf_up_dict = self.leaf_up()
        #             root_down_delta, new_id , root_down_dict = self.root_down_delta()
        #
        #         elif flag == 1:
        #             leaf_up_delta, id_mapping, leaf_up_dict = self.leaf_up()
        #
        #         elif flag == 2:
        #             root_down_delta, new_id , root_down_dict = self.root_down_delta()
        #
        #         else:
        #             raise ValueError
        #
        #         if leaf_up_delta < root_down_delta:
        #             # print('root down')
        #             # root down update and recompute root down delta
        #             flag = 2
        #             self.root_down_update(new_id,root_down_dict)
        #
        #         else:
        #             # leaf up update
        #             # print('leave up')
        #             flag = 1
        #             # print(self.tree_node[self.root_id].child_h)
        #             self.leaf_up_update(id_mapping,leaf_up_dict)
        #             # print(self.tree_node[self.root_id].child_h)
        #
        #             # update root down leave nodes' children
        #             if root_down_delta != 0:
        #                 for root_down_id, root_down_node in root_down_dict.items():
        #                     if root_down_node.child_h == 0:
        #                         root_down_node.children = self.tree_node[root_down_id].children
        count = 0
        for _ in LayerFirst(self.tree_node, self.root_id):
            count += 1
        assert len(self.tree_node) == count

    def deduct_se(self, leaf_id, root_id=None):
        '''
        需先调用build_code_tree构建编码树!
        root_id = None时表示根节点为编码树根节点
        '''
        node_dict = self.tree_node
        path_id = [leaf_id]
        current_id = leaf_id
        while True:
            parent_id = node_dict[current_id].parent
            if parent_id == root_id:
                break
            if node_dict[parent_id].partition == node_dict[current_id].partition:
                current_id = parent_id
                path_id[-1] = current_id
                continue
            path_id.append(parent_id)
            current_id = parent_id
        if root_id == None:
            path_id = path_id[0:-1]  #去除根节点
        g = []
        vol = []
        parent_vol = []
        feat_sim = []
        for e in path_id:
            g.append(node_dict[e].g)
            vol.append(node_dict[e].vol)
            parent_vol.append(node_dict[node_dict[e].parent].vol)
        g = torch.tensor(g)
        vol = torch.tensor(vol) + 1
        parent_vol = torch.tensor(parent_vol) + 1
        deduct_se = -(g / self.VOL * torch.log2(vol / parent_vol)).sum()
        return deduct_se