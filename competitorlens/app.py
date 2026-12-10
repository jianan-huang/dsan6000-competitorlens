"""Local research demo. Results are precomputed; E5 encodes only the query."""
import json
import threading
from pathlib import Path
import numpy as np
from fastapi import FastAPI,Query,HTTPException
from fastapi.staticfiles import StaticFiles

ROOT=Path(__file__).resolve().parents[1]
FINAL=ROOT/'output/competitorlens/final'
app=FastAPI(title='CompetitorLens',docs_url=None,redoc_url=None)
_encoder=None
_lock=threading.Lock()

@app.get('/api/search')
def search(q:str=Query(min_length=2,max_length=300),segment:str='Wireless in-ear',brands:str=''):
    global _encoder
    with _lock:
        if _encoder is None:
            import torch
            from transformers import AutoModel,AutoTokenizer
            from competitorlens.nlp_pipeline import encode,E5,E5_REVISION
            torch.set_num_threads(2)
            _encoder=(AutoTokenizer.from_pretrained(E5,revision=E5_REVISION),AutoModel.from_pretrained(E5,revision=E5_REVISION).eval(),encode)
        tok,model,encode=_encoder
        query=encode(['query: '+q],tok,model)
    passages=json.loads((FINAL/'data.json').read_text())['passages']
    vectors=np.load(FINAL/'passage_embeddings.npy',mmap_mode='r')
    selected=set(brands.split(',')) if brands else set()
    scores=(query @ vectors.T)[0]
    results=[];seen=set()
    for i in np.argsort(-scores):
        p=passages[int(i)]
        if p['segment']!=segment or selected and p['brand'] not in selected or p['review_id'] in seen:
            continue
        seen.add(p['review_id']);results.append({**p,'score':float(scores[i])})
        if len(results)==8:break
    return {'mode':'Live local E5 semantic retrieval','results':results}

app.mount('/report',StaticFiles(directory=str(FINAL/'report'),html=True,check_dir=False),name='report')
app.mount('/slides',StaticFiles(directory=str(FINAL/'slides'),html=True,check_dir=False),name='slides')
app.mount('/',StaticFiles(directory=str(FINAL/'demo'),html=True),name='demo')
