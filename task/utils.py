import torch

def accuracy(output, labels):
    pred = output.max(1)[1].type_as(labels)
    correct = pred.eq(labels).double()
    return (correct.sum() / len(labels) * 100.0).item()

def edge_sim_accuracy(output, test_edges, edge_labels, visiable=False):
    i_idx, j_idx = test_edges  # test_edge: shape (2, E)

    edge_preds = (output[i_idx, j_idx] > 0.5).float()
    if visiable:
        print(torch.mean(edge_preds))

    return (edge_labels == edge_preds).float().mean().item()

def edge_rec_accuracy(output, pos_edges, neg_edges):
    num_nodes = output.shape[0]
    i_idx, j_idx = pos_edges
    edge_labels = torch.zeros((num_nodes, num_nodes), dtype=torch.bool, device=output.device)
    edge_labels[i_idx, j_idx] = True
    edge_preds = output[i_idx, j_idx] > 0.5
    pos_acc = (edge_preds == edge_labels[i_idx, j_idx]).float().mean().item()

    i_idx, j_idx = neg_edges
    edge_labels = torch.ones((num_nodes, num_nodes), dtype=torch.bool, device=output.device)
    edge_labels[i_idx, j_idx] = True
    edge_preds = output[i_idx, j_idx] < 0.5
    neg_acc = (edge_preds == edge_labels[i_idx, j_idx]).float().mean().item()

    # print(pos_acc, neg_acc)

    return (pos_acc + neg_acc) / 2

def edge_sim_accuracy_sampled(output, edge_labels, visiable=False):
    edge_preds = output > 0.5
    if visiable:
        print(torch.mean(edge_preds))

    return (edge_labels == edge_preds).float().mean().item()

def edge_rec_accuracy_sampled(output, edge_labels):
    edge_preds = output > 0.5
    acc = (edge_preds == edge_labels).float().mean().item()

    # print(pos_acc, neg_acc)

    return acc