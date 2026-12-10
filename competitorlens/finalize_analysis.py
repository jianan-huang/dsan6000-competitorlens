"""Build transparent weighted summaries, figures, and the evidence-demo dataset."""
import json
import shutil
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'output/competitorlens'
FINAL=BASE/'final'
ASPECTS=['Sound','Comfort','Connection','Battery','Calls']
BRANDS=['TOZO','Soundcore','Samsung','Skullcandy','Sony','JBL']

def load(p):return json.loads(p.read_text())
def save(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False))

def aggregate_labels(labels):
    s=set(labels)-{'uncertain','neutral'}
    return 'mixed' if {'positive','negative'}<=s else next(iter(s)) if s else 'uncertain' if 'uncertain' in labels else 'neutral'

def interval(g):
    by=g.groupby('parent_asin').agg(num=('negative_weight','sum'),den=('weight','sum'))
    if len(by)<3:return (0.,1.)
    rng=np.random.default_rng(6000)
    ix=rng.integers(0,len(by),size=(400,len(by)))
    nums=by.num.to_numpy()[ix].sum(1);dens=by.den.to_numpy()[ix].sum(1)
    vals=nums/np.maximum(dens,1e-9)
    return tuple(float(x) for x in np.quantile(vals,[.025,.975]))

def main():
    FINAL.mkdir(parents=True,exist_ok=True)
    cloud=BASE/'cluster'
    nlp=BASE/'nlp'
    run=load(cloud/'run_summary.json'); ns=load(nlp/'nlp_summary.json')
    sample=pd.read_json(cloud/'model_sample.jsonl',lines=True,convert_dates=False)
    pred=pd.read_json(nlp/'aspect_predictions.jsonl',lines=True,convert_dates=False)
    labels=pred.groupby(['review_id','aspect'],sort=True).agg(sentiment=('prediction',lambda x:aggregate_labels(list(x))),confidence=('confidence','max')).reset_index()
    joined=labels.merge(sample,on='review_id',validate='many_to_one')
    joined['contains_negative']=joined.sentiment.isin(['negative','mixed'])
    joined['negative_weight']=joined.weight*joined.contains_negative
    summaries=[]
    for (brand,segment,aspect),g in joined.groupby(['brand','segment','aspect']):
        lo,hi=interval(g)
        population_weight=float(sample.loc[sample.brand.eq(brand)&sample.segment.eq(segment),'weight'].sum())
        summaries.append({'brand':brand,'segment':segment,'aspect':aspect,'sample_mentions':len(g),
                          'sample_products':int(g.parent_asin.nunique()),
                          'negative_share':float(g.negative_weight.sum()/g.weight.sum()),'ci_low':lo,'ci_high':hi,
                          'uncertain_share':float(g.loc[g.sentiment.eq('uncertain'),'weight'].sum()/g.weight.sum()),
                          'estimated_mentions':float(g.weight.sum()),
                          'mention_share':float(g.weight.sum()/population_weight),
                          'negative_review_share':float(g.negative_weight.sum()/population_weight)})
    sf=pd.DataFrame(summaries)
    sf.to_csv(FINAL/'aspect_summary.csv',index=False)
    joined.drop(columns=['clean_text','title']).to_csv(FINAL/'review_aspect_labels.csv',index=False)
    # Evidence is selected from actual model passages and is never generated prose.
    evidence=pred.merge(sample.drop(columns=['clean_text']),on='review_id',validate='many_to_one')
    evidence=evidence.merge(labels[['review_id','aspect','sentiment']],on=['review_id','aspect'])
    # A negative/mixed review-aspect summary must open to its negative passage.
    evidence['supports_negative']=evidence.prediction.eq('negative') & evidence.sentiment.isin(['negative','mixed'])
    evidence=evidence.sort_values(['supports_negative','confidence'],ascending=False).drop_duplicates(['review_id','aspect'])
    evidence_rows=evidence[['review_id','aspect','text','prediction','confidence','brand','segment','rating','year','timestamp','parent_asin','product_title','sentiment']].to_dict('records')
    passages=load(nlp/'retrieval_passages.json')
    vectors=np.load(nlp/'passage_embeddings.npy')
    qe=np.load(nlp/'query_embeddings.npy')
    queries=load(nlp/'research_queries.json')
    tf=TfidfVectorizer(ngram_range=(1,2),min_df=2,max_df=.98,max_features=40000,stop_words='english',sublinear_tf=True)
    X=tf.fit_transform([p['text'] for p in passages])
    lexical=(tf.transform(queries)@X.T).toarray()
    sem=qe@vectors.T
    retrieval=[];audit=[]
    for qi,q in enumerate(queries):
        methods={}
        for method,score in [('semantic',sem[qi]),('tfidf',lexical[qi])]:
            hits=[];seen=set();by_group={}
            for ix in np.argsort(-score):
                p=passages[int(ix)];key=(p['brand'],p['segment'])
                if p['review_id'] in seen or by_group.get(key,0)>=8:continue
                seen.add(p['review_id']);by_group[key]=by_group.get(key,0)+1
                hits.append({'passage_id':p['passage_id'],'score':float(score[ix])})
            methods[method]=hits
            for rank,h in enumerate(hits[:5],1):
                p=next(p for p in passages if p['passage_id']==h['passage_id'])
                audit.append({'query_id':qi,'query':q,'method':method,'rank':rank,'passage_id':p['passage_id'],'text':p['text']})
        retrieval.append({'query':q,'hits':methods['semantic'],'tfidf_hits':methods['tfidf']})
    save(FINAL/'retrieval_evaluation_candidates.json',audit)
    save(FINAL/'query_results.json',retrieval)
    # Random balanced real-domain review set. Labels will record assistant provenance.
    audit_rows=pred.groupby('aspect',group_keys=False).sample(n=12,random_state=6000)
    save(FINAL/'sentiment_evaluation_candidates.json',audit_rows[['review_id','aspect','target','text']].to_dict('records'))
    pd.DataFrame(load(cloud/'brand_summary.json')).to_csv(FINAL/'brand_summary.csv',index=False)
    products=pd.DataFrame(load(cloud/'product_summary.json'))
    mix=products.groupby(['brand','segment']).agg(product_equal_mean_rating=('mean_rating','mean'),products=('parent_asin','nunique')).reset_index()
    mix.to_csv(FINAL/'product_mix_sensitivity.csv',index=False)
    year=pd.DataFrame(load(cloud/'brand_year.json'))
    standardized=[]
    for segment,ys in year.groupby('segment'):
        eligible=ys.groupby('brand').reviews.sum(); good=eligible[eligible>=1000].index
        ys=ys[ys.brand.isin(good)]
        common=set.intersection(*[set(g.year) for _,g in ys.groupby('brand')])
        ys=ys[ys.year.isin(common)]
        year_weights=ys.groupby('year').reviews.sum();year_weights=year_weights/year_weights.sum()
        for b,g in ys.groupby('brand'):
            standardized.append({'brand':b,'segment':segment,'year_standardized_mean_rating':float(sum(row.mean_rating*year_weights.loc[row.year] for row in g.itertuples())), 'common_years':sorted(common)})
    save(FINAL/'year_sensitivity.json',standardized)
    # Opportunities require negative examples in at least two brands.
    descriptions={
      'Battery':('Make charging failures easier to diagnose','Investigate unclear charging states and premature battery problems.','Test charging-state indicators and recovery instructions with users who encountered charging failures.'),
      'Connection':('Improve connection recovery','Investigate pairing friction and interruptions across everyday devices.','Run device-switching and reconnection tasks, recording recovery time and user confusion.'),
      'Comfort':('Support fit selection before long use','Investigate fit, discomfort and secure-wear needs.','Test alternative ear-tip guidance and fit options across different ear shapes and activities.'),
      'Calls':('Make call quality easier to verify','Investigate microphone and call-quality feedback.','Compare voice recordings and remote-call tasks in quiet and noisy settings.'),
      'Sound':('Set clearer sound expectations','Investigate sound balance and listening expectations behind negative feedback.','Test sound presets and product explanations with listeners who report mismatched expectations.')}
    opp=[]
    inear=sf[(sf.segment=='Wireless in-ear')&(sf.sample_mentions>=30)]
    ranked=inear.groupby('aspect').negative_review_share.mean().sort_values(ascending=False)
    for aspect in ranked.index:
        supported=inear[(inear.aspect==aspect)&(inear.negative_share>=.15)]
        brands=supported.sort_values('negative_share',ascending=False).brand.tolist()
        if len(brands)<2:continue
        title,desc,validation=descriptions[aspect]
        opp.append({'title':title,'description':desc,'validation':validation,'aspect':aspect,'segment':'Wireless in-ear','brands':brands,
                    'scope':f'Negative model-labeled evidence in {len(brands)} selected brands; inspect source passages'})
        if len(opp)==3:break
    sample_groups=sample.groupby(['brand','segment']).size().reset_index(name='reviews').to_dict('records')
    data={'meta':{'source_reviews':run['source_review_rows'],'raw_headphone_reviews':run['headphone_raw_joined_rows'],
            'clean_headphone_reviews':run['headphone_clean_rows'],'core_reviews':run['core_rows'],'model_reviews':ns['reviews'],
            'completed_date':ns['completed_utc'][:10],'sample_brand_segment':sample_groups,
            'scope':'All valid core reviews for rating context; inverse-stratum-weighted English-heuristic sample for aspect analysis.'},
          'segments':['Wireless in-ear','Wireless over-ear'],'brands':BRANDS,
          'brand_summary':load(cloud/'brand_summary.json'),'brand_year':load(cloud/'brand_year.json'),
          'aspect_summary':summaries,'evidence':evidence_rows,'passages':passages,'queries':retrieval,'opportunities':opp,
          'product_mix_sensitivity':mix.to_dict('records'),'year_sensitivity':standardized}
    save(FINAL/'data.json',data)
    shutil.copy2(nlp/'passage_embeddings.npy',FINAL/'passage_embeddings.npy')
    demo=FINAL/'demo';shutil.copytree(ROOT/'competitorlens/web',demo,dirs_exist_ok=True)
    (demo/'data.js').write_text('window.CL_DATA='+json.dumps(data,ensure_ascii=False,allow_nan=False)+';\n')
    charts(FINAL,data,run,ns)
    print(json.dumps({'clean_rows':run['headphone_clean_rows'],'core_rows':run['core_rows'],'sample':len(sample),'aspect_pairs':len(pred),'opportunities':opp},indent=2))

def charts(final,data,run,ns):
    figdir=final/'figures';figdir.mkdir(exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','axes.labelcolor':'#334155','text.color':'#10182e','savefig.facecolor':'white'})
    b=pd.DataFrame(data['brand_summary']);b=b[b.segment.eq('Wireless in-ear')].set_index('brand').loc[BRANDS]
    fig,ax=plt.subplots(figsize=(8.6,4));ax.barh(b.index,b.reviews/1000,color='#19867b');ax.invert_yaxis();ax.set_xlabel('Cleaned reviews (thousands)');ax.set_title('Brand coverage varies substantially',loc='left');
    for i,v in enumerate(b.reviews):ax.text(v/1000+1,i,f'{v:,}',va='center',fontsize=10)
    ax.set_xlim(0,max(b.reviews)/1000*1.2);fig.tight_layout();fig.savefig(figdir/'brand_coverage.png',dpi=180);plt.close(fig)
    sf=pd.DataFrame(data['aspect_summary']);ine=sf[sf.segment.eq('Wireless in-ear')]
    mat=ine.pivot(index='brand',columns='aspect',values='negative_share').reindex(index=BRANDS,columns=ASPECTS)
    fig,ax=plt.subplots(figsize=(8.8,4.8));im=ax.imshow(mat.to_numpy()*100,cmap='OrRd',vmin=0,vmax=80,aspect='auto');ax.set_xticks(range(5),ASPECTS);ax.set_yticks(range(6),BRANDS)
    for y in range(6):
        for x in range(5):
            value=mat.iloc[y,x]
            if pd.notna(value):ax.text(x,y,f'{value*100:.1f}%',ha='center',va='center',color='white' if value>.5 else '#10182e',fontsize=11)
    ax.set_title('Negative feedback differs by experience aspect',loc='left',pad=18);fig.colorbar(im,ax=ax,label='Weighted share containing negative feedback (%)',shrink=.85);fig.tight_layout();fig.savefig(figdir/'aspect_heatmap.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8.6,4.2));x=np.arange(len(BRANDS));ax.bar(x-.18,b.mean_rating,width=.36,label='Review weighted',color='#007c73');mix=pd.DataFrame(data['product_mix_sensitivity']);mix=mix[mix.segment.eq('Wireless in-ear')].set_index('brand').reindex(BRANDS);ax.bar(x+.18,mix.product_equal_mean_rating,width=.36,label='Product-family equal weight',color='#93b8b2');ax.set_xticks(x,BRANDS,rotation=15);ax.set_ylim(1,5);ax.set_ylabel('Mean star rating');ax.set_title('Product mix changes the brand comparison',loc='left');ax.legend(frameon=False,loc='lower right');fig.tight_layout();fig.savefig(figdir/'product_mix.png',dpi=180);plt.close(fig)
    stages=load(BASE/'cluster/spark_stages.json');executors=load(BASE/'cluster/spark_executors.json');ex=[e for e in executors if e['id']!='driver' and e.get('totalTasks',0)>0]
    fig,ax=plt.subplots(figsize=(7.5,3.4));ax.bar([f'Worker {i+1}' for i in range(len(ex))],[e['totalTasks'] for e in ex],color='#19867b');ax.set_ylabel('Tasks');ax.set_title('The Spark workload ran on three workers',loc='left');
    for i,e in enumerate(ex):ax.text(i,e['totalTasks'],str(e['totalTasks']),ha='center',va='bottom')
    fig.tight_layout();fig.savefig(figdir/'worker_tasks.png',dpi=180);plt.close(fig)

if __name__=='__main__':main()
