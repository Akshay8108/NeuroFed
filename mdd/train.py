import argparse
import json
from pathlib import Path
import torch
from .data import synthetic_partitions, load_client, prepare_manifest
from .federated import LocalClient, Coordinator, evaluate


def train(root, output, channels=3, rounds=5, epochs=1, aux_dim=0, demo=False):
    torch.manual_seed(42); torch.set_num_threads(1)
    root, output = Path(root), Path(output); output.mkdir(parents=True,exist_ok=True)
    config={'channels':channels,'hidden':24,'aux_dim':aux_dim}
    clients=[LocalClient(p,config) for p in sorted(root.glob('client*.npz'))]
    if len(clients)<2: raise ValueError('At least two client files required')
    holdout, ids=load_client(root/'holdout.npz',channels,aux_dim)
    seen=set(ids)
    for client in clients:
        if seen & client.subjects: raise ValueError('Subject leakage across partitions')
        seen |= client.subjects
    coordinator=Coordinator(config); history=[]
    for r in range(rounds):
        windows=coordinator.round(clients,epochs)
        history.append({'round':r+1,'clients':len(clients),'training_windows':windows})
    # Evaluate only after the final round; do not tune on this holdout.
    metrics=evaluate(coordinator.model,holdout)
    torch.save({'state':coordinator.model.state_dict(),'config':config,'synthetic':demo},output/'model.pt')
    report={'synthetic':demo,'clients':len(clients),'rounds':history,'metrics':metrics,'config':config,'holdout_subjects':len(ids),'evaluation_unit':'EEG window'}
    (output/'report.json').write_text(json.dumps(report,indent=2)); return report


def main():
    p=argparse.ArgumentParser();p.add_argument('--data',default='data/demo');p.add_argument('--output',default='artifacts');p.add_argument('--channels',type=int,default=3);p.add_argument('--rounds',type=int,default=5);p.add_argument('--epochs',type=int,default=1);p.add_argument('--aux-dim',type=int,default=0);p.add_argument('--demo',action='store_true');p.add_argument('--manifest');p.add_argument('--window',type=int,default=128);a=p.parse_args()
    if min(a.rounds,a.epochs,a.channels,a.window)<1 or a.aux_dim<0: p.error('Invalid configuration')
    if a.demo and a.manifest: p.error('Choose demo or manifest, not both')
    if a.demo: synthetic_partitions(a.data,a.channels,aux_dim=a.aux_dim)
    if a.manifest: prepare_manifest(a.manifest,a.data,a.window,a.channels)
    print(json.dumps(train(a.data,a.output,a.channels,a.rounds,a.epochs,a.aux_dim,a.demo),indent=2))
if __name__=='__main__': main()
