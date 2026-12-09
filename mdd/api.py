from pathlib import Path
import os, json
from functools import lru_cache
import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from .data import normalize
from .model import EEGModel
from .explain import explain

ROOT=Path(__file__).resolve().parents[1]; ART=Path(os.getenv('ARTIFACT_DIR',str(ROOT/'artifacts')))
app=FastAPI(title='Federated EEG Research Lab',version='1.0')
app.mount('/static',StaticFiles(directory=ROOT/'static'),name='static')
class Input(BaseModel):
    eeg: list[list[float]]
    aux: list[list[float]]|None=None

@lru_cache(maxsize=1)
def load():
    if not (ART/'model.pt').exists(): raise HTTPException(503,'Train a model before starting inference')
    torch.set_num_threads(1)
    cp=torch.load(ART/'model.pt',map_location='cpu',weights_only=True);model=EEGModel(**cp['config']);model.load_state_dict(cp['state']);model.eval();return model,cp

@app.get('/')
def home(): return FileResponse(ROOT/'static/index.html')
@app.get('/health')
def health(): return {'status':'ok','checkpoint_available':(ART/'model.pt').exists()}
@app.get('/api/report')
def report():
    if not (ART/'report.json').exists(): raise HTTPException(503,'Training report unavailable')
    return json.loads((ART/'report.json').read_text())

@app.post('/api/predict')
def predict(payload:Input):
    # Restrict public demo to synthetic examples. Real data should remain in local research environments.
    model,cp=load()
    if cp['synthetic'] is not True: raise HTTPException(403,'Public inference is restricted to synthetic demo checkpoints')
    try:
        if not 8<=len(payload.eeg)<=2048 or any(len(row)!=model.channels for row in payload.eeg): raise ValueError('Invalid EEG dimensions')
        x=torch.from_numpy(normalize(np.array([payload.eeg],dtype=np.float32))); aux=None
        if model.aux_dim:
            if payload.aux is None or not 1<=len(payload.aux)<=2048 or any(len(row)!=model.aux_dim for row in payload.aux): raise ValueError('Invalid auxiliary dimensions')
            a=np.asarray([payload.aux],dtype=np.float32)
            if not np.isfinite(a).all(): raise ValueError('Nonfinite auxiliary values')
            aux=torch.from_numpy(a)
        with torch.no_grad(): probs=model(x,aux).softmax(1)[0].tolist()
        return {'synthetic':True,'class_index':int(np.argmax(probs)),'scores':probs,'attribution':explain(model,x,aux),'disclaimer':'Synthetic research demonstration; not a diagnosis or clinical probability.'}
    except (ValueError,TypeError,OverflowError) as e: raise HTTPException(422,str(e)) from e
