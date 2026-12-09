from pathlib import Path
import csv
import numpy as np
import torch
from torch.utils.data import TensorDataset


def normalize(x):
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 3 or not np.isfinite(x).all():
        raise ValueError('Expected finite EEG [samples, time, channels]')
    return (x - x.mean(axis=1, keepdims=True)) / np.maximum(x.std(axis=1, keepdims=True), 1e-6)


def load_client(path, channels, aux_dim=0):
    # Files stay at each simulated client. No pickle deserialization.
    with np.load(path, allow_pickle=False) as f:
        x, y, ids = normalize(f['eeg']), f['labels'], f['subject_ids'].astype(str)
        if x.shape[2] != channels or len(x) != len(y) or len(y) != len(ids) or y.ndim != 1 or ids.ndim != 1 or not len(y) or not np.isin(y, [0, 1]).all():
            raise ValueError('Invalid channel count, labels or subject IDs')
        tensors = [torch.from_numpy(x), torch.as_tensor(y, dtype=torch.long)]
        if aux_dim:
            a = f['aux'].astype(np.float32)
            if a.ndim != 3 or a.shape[0] != len(x) or a.shape[2] != aux_dim or not np.isfinite(a).all():
                raise ValueError('Invalid auxiliary feature shape')
            tensors.append(torch.from_numpy(a))
    return TensorDataset(*tensors), set(ids.tolist())


def synthetic_partitions(root, channels=3, seed=42, aux_dim=0):
    root = Path(root); root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    for site in range(4):
        xs, ys, ids, aa = [], [], [], []
        for s in range(12):
            y = s % 2
            for _ in range(4):
                t = np.arange(64) / 64
                signal = rng.normal(0, .35, (64, channels))
                signal[:, 0] += np.sin(2*np.pi*(4 if y else 10)*t + rng.uniform(0, 6.28))
                if channels > 1: signal[:,1] += .3*np.sin(2*np.pi*7*t)
                xs.append(signal); ys.append(y); ids.append(f'synthetic-{site}-{s}')
                if aux_dim: aa.append(rng.normal(y*.3, 1, (16, aux_dim)))
        extra = {'aux': np.asarray(aa, dtype=np.float32)} if aux_dim else {}
        np.savez_compressed(root / (f'client{site}.npz' if site < 3 else 'holdout.npz'), eeg=np.asarray(xs,dtype=np.float32), labels=ys, subject_ids=ids, **extra)


def prepare_manifest(manifest, output, window=128, channels=3):
    """Convert authorized local .npy recordings into client NPZs.
    CSV columns: subject_id,site,label,path; site=holdout for test subjects.
    Each .npy is [time, channels], already filtered/resampled and channel-aligned.
    """
    root = Path(output); root.mkdir(parents=True, exist_ok=True)
    sites, subjects = {}, {}
    with open(manifest, newline='') as f:
        for row in csv.DictReader(f):
            sid, site, y = row['subject_id'], row['site'], int(row['label'])
            if y not in (0,1) or not site or not site.replace('-', '').replace('_','').isalnum(): raise ValueError('Bad site or label')
            if sid in subjects and subjects[sid] != (site,y): raise ValueError('Subject overlap or inconsistent label')
            subjects[sid] = (site,y)
            path = Path(row['path']); path = path if path.is_absolute() else Path(manifest).parent/path
            x = np.load(path, allow_pickle=False)
            if x.ndim != 2 or x.shape[1] != channels or not np.isfinite(x).all() or len(x)<window: raise ValueError(f'Bad recording for {sid}')
            a,b,c = sites.setdefault(site, ([],[],[]))
            for start in range(0,len(x)-window+1,window):
                a.append(x[start:start+window]); b.append(y); c.append(sid)
    if 'holdout' not in sites or len(sites)<3: raise ValueError('Need two or more clients and a holdout site')
    for site,(x,y,ids) in sites.items():
        np.savez_compressed(root / ('holdout.npz' if site=='holdout' else f'client-{site}.npz'), eeg=np.asarray(x,dtype=np.float32), labels=y, subject_ids=ids)
