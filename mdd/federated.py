import copy
import torch
from torch import nn
from torch.utils.data import DataLoader
from .model import EEGModel
from .data import load_client


def fedavg(updates):
    """Sample-weighted aggregation. Each update is (state_dict, sample_count)."""
    if not updates or any(n <= 0 for _, n in updates): raise ValueError('Invalid update weights')
    keys = list(updates[0][0]); total = sum(n for _,n in updates)
    result = {}
    for state,n in updates:
        if set(state) != set(keys): raise ValueError('Incompatible state keys')
        for k in keys:
            if state[k].shape != updates[0][0][k].shape or state[k].dtype != updates[0][0][k].dtype or not torch.isfinite(state[k]).all(): raise ValueError('Invalid model update')
    for k in keys:
        if not updates[0][0][k].is_floating_point():
            if not all(torch.equal(s[k],updates[0][0][k]) for s,_ in updates): raise ValueError('Nonfloating buffers disagree')
            result[k] = updates[0][0][k].clone()
        else:
            result[k] = sum(s[k].detach().cpu() * (n/total) for s,n in updates)
    return result


class LocalClient:
    def __init__(self, path, config):
        self.dataset, self.subjects = load_client(path, config['channels'], config['aux_dim'])
        self.config = config

    def train(self, state, epochs=1):
        model = EEGModel(**self.config); model.load_state_dict(copy.deepcopy(state))
        optimizer = torch.optim.Adam(model.parameters(), lr=.003)
        for _ in range(epochs):
            for x,y,*aux in DataLoader(self.dataset,batch_size=16,shuffle=True):
                optimizer.zero_grad(); loss=nn.functional.cross_entropy(model(x, *aux), y); loss.backward(); optimizer.step()
        return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}, len(self.dataset)


class Coordinator:
    def __init__(self, config): self.model = EEGModel(**config)
    def round(self, clients, epochs=1):
        state = self.model.state_dict()
        updates = [client.train(state,epochs) for client in clients]
        self.model.load_state_dict(fedavg(updates))
        return sum(n for _,n in updates)


def evaluate(model, dataset):
    cm = torch.zeros(2,2,dtype=torch.int64); total_loss=0
    model.eval()
    with torch.no_grad():
        for x,y,*aux in DataLoader(dataset,batch_size=32):
            logits=model(x,*aux); total_loss+=nn.functional.cross_entropy(logits,y,reduction='sum').item()
            for a,b in zip(y,logits.argmax(1)): cm[a,b]+=1
    tn,fp,fn,tp = cm.flatten().tolist(); n=tn+fp+fn+tp
    return {'accuracy':(tn+tp)/n,'loss':total_loss/n,'sensitivity':tp/(tp+fn) if tp+fn else None,'specificity':tn/(tn+fp) if tn+fp else None,'confusion_matrix':cm.tolist(),'windows':n}
