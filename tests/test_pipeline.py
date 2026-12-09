import numpy as np
import pytest
import torch
from mdd.model import EEGModel
from mdd.federated import fedavg
from mdd.data import synthetic_partitions
from mdd.train import train
from mdd.explain import explain

def test_weighted_average():
    assert fedavg([({'x':torch.tensor([1.])},1),({'x':torch.tensor([5.])},3)])['x'].item()==4
    with pytest.raises(ValueError): fedavg([({'x':torch.tensor([1.])},0)])

def test_model_and_attribution():
    torch.set_num_threads(1); model=EEGModel(aux_dim=2); x=torch.randn(1,32,3); a=torch.randn(1,8,2)
    assert model(x,a).shape==(1,2)
    scores=explain(model,x,a)['scores'];assert len(scores)==3 and sum(scores)==pytest.approx(1)

def test_training(tmp_path):
    data=tmp_path/'data'; synthetic_partitions(data); report=train(data,tmp_path/'out',rounds=2,demo=True)
    assert report['synthetic'] and report['clients']==3 and len(report['rounds'])==2
    assert sum(map(sum,report['metrics']['confusion_matrix']))==48
    with np.load(data/'client0.npz') as f: arrays={k:f[k] for k in f.files}
    np.savez(data/'client1.npz',**arrays)
    with pytest.raises(ValueError,match='leakage'): train(data,tmp_path/'out',rounds=1,demo=True)

def test_api(tmp_path,monkeypatch):
    from fastapi.testclient import TestClient
    import mdd.api as api
    data=tmp_path/'data'; synthetic_partitions(data); train(data,tmp_path/'out',rounds=1,demo=True)
    monkeypatch.setattr(api,'ART',tmp_path/'out');api.load.cache_clear()
    client=TestClient(api.app)
    assert client.get('/').status_code==200
    assert client.get('/health').json()['checkpoint_available']
    assert client.get('/api/report').json()['synthetic']
    result=client.post('/api/predict',json={'eeg':np.random.default_rng(1).normal(size=(64,3)).tolist()})
    assert result.status_code==200 and len(result.json()['attribution']['scores'])==3
    assert client.post('/api/predict',json={'eeg':[[0,1]]}).status_code==422
    api.load.cache_clear()
