"""CPU-only evidence retrieval and aspect sentiment inference; no paid APIs."""
import argparse
import gc
import hashlib
import json
import os
import platform
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

E5 = 'intfloat/e5-small-v2'
ABSA = 'yangheng/deberta-v3-base-absa-v1.1'
# Revisions observed in the completed cloud cache; retain the exact model assets.
E5_REVISION = 'ffb93f3bd4047442299a41ebb6fa998a38507c52'
ABSA_REVISION = '10c9dff335a44073e1352360c3a7bc54dc58eb01'
ASPECTS = {
    'Sound': (r'\b(sound|audio|bass|treble|volume|music|noise cancell\w*|anc|noise isolat\w*)\b', 'sound quality'),
    'Comfort': (r'\b(comfort\w*|fit|fits|fitting|ear tips?|ear canal|pain\w*|hurt\w*|fall out|stay in)\b', 'comfort and fit'),
    'Connection': (r'\b(bluetooth|connect\w*|disconnect\w*|paired|pairing|sync\w*|latency|signal|cut\w* out|drop\w* out)\b', 'Bluetooth connection'),
    'Battery': (r'\b(batter\w*|charg(?:e|es|ed|ing|er)|charging case)\b', 'battery life and charging'),
    'Calls': (r'\b(microphone|mic|calls|calling|phone call|voice quality|zoom|meetings?)\b', 'microphone and call quality'),
}
QUERIES = [
    'Earbuds disconnect or lose audio during use',
    'Battery stops charging or loses capacity',
    'Earbuds hurt or fall out during exercise',
    'Microphone sounds unclear during phone calls',
    'Sound quality is good but Bluetooth connection is unreliable',
    'Headphones are comfortable for long listening sessions',
    'Left and right earbuds stop working together',
    'Charging case does not charge the earbuds',
    'Noise cancellation does not block background noise',
    'Bluetooth pairing with a computer is difficult',
]

def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2))

def passages(text):
    parts = re.split(r'(?<=[.!?])\s+|\n+', text)
    pieces = []
    for part in parts:
        words = part.split()
        for start in range(0, len(words), 70):
            p = ' '.join(words[start:start+80])
            if len(p) >= 12:
                pieces.append(p)
    # Bounded context, explicitly recorded; preserve aspect-containing passages.
    selected = list(range(min(3, len(pieces))))
    for pattern, _ in ASPECTS.values():
        matches = [i for i, x in enumerate(pieces) if re.search(pattern, x, re.I)]
        selected.extend(matches[:2])
    return [pieces[i] for i in sorted(set(selected))[:10]]

def encode(texts, tokenizer, model, batch_size=16):
    outputs = []
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            x = tokenizer(texts[start:start+batch_size], padding=True, truncation=True, max_length=192, return_tensors='pt')
            h = model(**x).last_hidden_state
            mask = x['attention_mask'].unsqueeze(-1).bool()
            v = h.masked_fill(~mask, 0).sum(1) / mask.sum(1).clamp(min=1)
            outputs.append(torch.nn.functional.normalize(v, p=2, dim=1).cpu().numpy())
    return np.concatenate(outputs).astype('float32')

def main(a):
    torch.set_num_threads(a.threads)
    output = Path(a.output)
    output.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(x) for x in Path(a.sample).read_text().splitlines() if x.strip()]
    if a.limit:
        rows = rows[:a.limit]
    start = time.monotonic()
    docs = []
    pairs = []
    for r in rows:
        chunks = passages(r['clean_text'])
        for j, text in enumerate(chunks):
            docs.append({'passage_id': r['review_id'][:20] + f'-{j}', 'review_id': r['review_id'],
                         'text': text, 'brand': r['brand'], 'segment': r['segment'],
                         'rating': r['rating'], 'year': r['year'], 'timestamp': r['timestamp'],
                         'parent_asin': r['parent_asin'], 'product_title': r['product_title']})
        for aspect, (pattern, target) in ASPECTS.items():
            matched = [text for text in chunks if re.search(pattern, text, re.I)]
            for text in matched[:2]:
                pairs.append({'review_id': r['review_id'], 'aspect': aspect, 'target': target, 'text': text})
    write_json(output / 'retrieval_passages.json', docs)
    write_json(output / 'aspect_rules.json', {k: {'pattern':v[0], 'target':v[1]} for k,v in ASPECTS.items()})
    print(json.dumps({'phase': 'prepared', 'reviews': len(rows), 'passages': len(docs), 'aspect_pairs': len(pairs)}), flush=True)
    t = time.monotonic()
    tok = AutoTokenizer.from_pretrained(E5, revision=E5_REVISION)
    model = AutoModel.from_pretrained(E5, revision=E5_REVISION).eval()
    emb = encode(['passage: '+d['text'] for d in docs], tok, model)
    np.save(output / 'passage_embeddings.npy', emb)
    qe = encode(['query: '+q for q in QUERIES], tok, model)
    np.save(output / 'query_embeddings.npy', qe)
    write_json(output / 'research_queries.json', QUERIES)
    semantic = []
    for q, scores in zip(QUERIES, qe @ emb.T):
        seen = set(); hits = []
        for idx in np.argsort(-scores):
            d = docs[int(idx)]
            if d['review_id'] not in seen:
                hits.append({'passage_id': d['passage_id'], 'score': float(scores[idx])})
                seen.add(d['review_id'])
            if len(hits) == 10:
                break
        semantic.append({'query':q,'hits':hits})
    write_json(output / 'semantic_query_results.json', semantic)
    embedding_seconds = time.monotonic()-t
    del model, tok
    gc.collect()
    print(json.dumps({'phase':'embeddings_complete','seconds':round(embedding_seconds,2)}), flush=True)
    tok = AutoTokenizer.from_pretrained(ABSA, revision=ABSA_REVISION)
    model = AutoModelForSequenceClassification.from_pretrained(ABSA, revision=ABSA_REVISION).eval()
    labels = {int(k):v.lower() for k,v in model.config.id2label.items()}
    checks = [
        ('The sound quality is excellent.', 'sound quality', 'positive'),
        ('The sound quality is terrible.', 'sound quality', 'negative'),
        ('The battery life is excellent.', 'battery life', 'positive'),
        ('The battery life is terrible.', 'battery life', 'negative'),
        ('These earbuds are very comfortable.', 'comfort', 'positive'),
        ('These earbuds hurt my ears.', 'comfort', 'negative'),
        ('The sound is great but the battery is terrible.', 'sound', 'positive'),
        ('The sound is great but the battery is terrible.', 'battery', 'negative'),
        ('The Bluetooth connection is stable.', 'Bluetooth connection', 'positive'),
        ('The Bluetooth connection keeps dropping.', 'Bluetooth connection', 'negative'),
    ]
    def infer(texts, targets):
        with torch.inference_mode():
            x = tok(texts, text_pair=targets, padding=True, truncation=True, max_length=192, return_tensors='pt')
            return torch.softmax(model(**x).logits, -1).cpu().numpy()
    check_results = []
    for text, target, expected in checks:
        probs=infer([text],[target])[0]; idx=int(probs.argmax())
        check_results.append({'text':text,'target':target,'expected':expected,'predicted':labels[idx], 'confidence':float(probs[idx])})
    check_accuracy = sum(x['expected']==x['predicted'] for x in check_results)/len(check_results)
    write_json(output / 'synthetic_sanity_checks.json', {'description':'Authored diagnostic examples; not real-review accuracy or a human gold test.', 'accuracy':check_accuracy,'examples':check_results})
    if check_accuracy < .7:
        raise RuntimeError('ABSA failed basic diagnostic checks; do not publish sentiment rates')
    t = time.monotonic()
    checkpoint = output / 'aspect_predictions.jsonl'
    complete = 0
    with checkpoint.open('w') as stream:
        for k in range(0,len(pairs),a.batch_size):
            batch = pairs[k:k+a.batch_size]
            p = infer([b['text'] for b in batch], [b['target'] for b in batch])
            for b, prob in zip(batch,p):
                idx=int(prob.argmax()); conf=float(prob[idx])
                b.update({'prediction': labels[idx] if conf>=.60 else 'uncertain', 'confidence':conf,
                          'probabilities':{labels[j]:float(v) for j,v in enumerate(prob)}})
                stream.write(json.dumps(b,ensure_ascii=False)+'\n')
            complete += len(batch)
            if k % (a.batch_size*50) == 0:
                stream.flush()
                print(json.dumps({'phase':'absa','completed_pairs':complete,'total_pairs':len(pairs),'seconds':round(time.monotonic()-t,1)}),flush=True)
            if time.monotonic()-start > a.max_seconds:
                raise RuntimeError('Time limit reached; checkpoint saved, full outputs not marked complete')
    absa_seconds=time.monotonic()-t
    summary={'status':'complete','execution_host':platform.node(),'execution_mode':'ec2_cpu',
             'completed_utc':datetime.now(timezone.utc).isoformat(),'reviews':len(rows),'passages':len(docs),'aspect_pairs':len(pairs),
             'embedding_model':E5,'sentiment_model':ABSA,'torch_version':torch.__version__,
             'threads':a.threads,'max_tokens':192,'max_passages_per_review':10,'max_passages_per_aspect':2,
             'confidence_threshold':.60,'embedding_seconds':round(embedding_seconds,3),'absa_seconds':round(absa_seconds,3),
             'total_seconds':round(time.monotonic()-start,3),'paid_api_calls':0,
             'sample_sha256':hashlib.sha256(Path(a.sample).read_bytes()).hexdigest(),
             'scope':'Lexicon-based aspect candidates; pretrained aspect sentiment on bounded passages; weighted sample only.'}
    write_json(output / 'nlp_summary.json', summary)
    print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--sample',required=True);p.add_argument('--output',required=True)
    p.add_argument('--threads',type=int,default=2);p.add_argument('--batch-size',type=int,default=8)
    p.add_argument('--max-seconds',type=int,default=9000);p.add_argument('--limit',type=int,default=0)
    main(p.parse_args())
