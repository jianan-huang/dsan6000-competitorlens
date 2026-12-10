"""Score saved model outputs against explicitly assistant-authored pilot references."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

ROOT=Path(__file__).resolve().parents[1]
F=ROOT/'output/competitorlens/final'

def read(name):return json.loads((F/name).read_text())

def main():
    references=read('sentiment_reference.json')
    candidates=read('sentiment_evaluation_candidates.json')
    predictions=pd.read_json(ROOT/'output/competitorlens/nlp/aspect_predictions.jsonl',lines=True,convert_dates=False)
    true=[];pred=[];details=[]
    assert len(references['labels'])==len(candidates)
    for c,r in zip(candidates,references['labels']):
        assert r['review_id']==c['review_id'] and r['aspect']==c['aspect'] and r['text']==c['text']
        match=predictions[(predictions.review_id==c['review_id'])&(predictions.aspect==c['aspect'])&(predictions.text==c['text'])]
        assert len(match)==1
        prediction=match.iloc[0].prediction
        true.append(r['reference']);pred.append(prediction)
        details.append({**r,'prediction':prediction,'correct':r['reference']==prediction})
    reference_classes=sorted(set(true))
    classes=sorted(set(true)|set(pred))
    sent={'n':len(true),'accuracy':float(accuracy_score(true,pred)),
          'macro_f1':float(f1_score(true,pred,labels=reference_classes,average='macro',zero_division=0)),
          'macro_f1_classes':reference_classes,'abstentions_count_as_accuracy_errors':True,
          'classes':classes,'confusion_matrix':confusion_matrix(true,pred,labels=classes).tolist(),
          'uncertain_predictions':pred.count('uncertain'),
          'provenance':references['provenance'],'details':details}
    retrieval=read('retrieval_reference.json');cand=read('retrieval_evaluation_candidates.json')
    assert len(cand)==len(retrieval['labels'])
    rs=[]
    for c,r in zip(cand,retrieval['labels']):
        assert c['passage_id']==r['passage_id'] and c['query_id']==r['query_id'] and c['method']==r['method'] and c['rank']==r['rank']
        rs.append({**c,**r})
    df=pd.DataFrame(rs);per=df.groupby(['query_id','method']).relevant.mean().unstack()
    ret={'questions':int(df.query_id.nunique()),'judged_positions':len(df),
         'semantic_precision_at_5':float(per.semantic.mean()),
         'tfidf_precision_at_5':float(per.tfidf.mean()),
         'query_results':per.reset_index().to_dict('records'),
         'criteria':retrieval['criteria'],'provenance':retrieval['provenance']}
    result={'sentiment':sent,'retrieval':ret,'interpretation':'Exploratory assistant-reviewed pilot. References are not independent human annotations; no threshold or model tuning used these judgments.'}
    (F/'evaluation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    if (F/'data.json').exists():
        data=read('data.json')
        data['evaluation']={'sentiment_agreement':sent['accuracy'],'sentiment_n':sent['n'],
                            'retrieval_questions':ret['questions'],'semantic_precision_at_5':ret['semantic_precision_at_5'],
                            'tfidf_precision_at_5':ret['tfidf_precision_at_5'],
                            'provenance':'Assistant-reviewed pilot; independent human validation pending.'}
        (F/'data.json').write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False))
        (F/'demo/data.js').write_text('window.CL_DATA='+json.dumps(data,ensure_ascii=False,allow_nan=False)+';\n')
    print(json.dumps({k:{x:v for x,v in d.items() if x!='details'} for k,d in result.items() if isinstance(d,dict)},indent=2))

if __name__=='__main__':main()
