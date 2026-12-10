"""Non-exhaustive title audit and accessory-exclusion sensitivity."""
import json
from pathlib import Path
import pandas as pd

B=Path(__file__).resolve().parents[1]/'output/competitorlens'

def main():
    p=pd.DataFrame(json.loads((B/'cluster/product_summary.json').read_text()))
    sample=pd.read_json(B/'cluster/model_sample.jsonl',lines=True,convert_dates=False)
    flagged=p[p.product_title.str.contains(r'^(?:Soundcore Anker Charging Case|JBL (?:Headphone )?Charging Case|TOZO T10-[LR])',regex=True,case=False)]
    changes=[]
    for (brand,segment),g in p.groupby(['brand','segment']):
        c=g[~g.parent_asin.isin(flagged.parent_asin)]
        if len(c)==len(g):continue
        changes.append({'brand':brand,'segment':segment,
            'original_review_weighted_rating':float((g.reviews*g.mean_rating).sum()/g.reviews.sum()),
            'excluding_flagged_review_weighted_rating':float((c.reviews*c.mean_rating).sum()/c.reviews.sum()),
            'original_product_equal_rating':float(g.mean_rating.mean()),
            'excluding_flagged_product_equal_rating':float(c.mean_rating.mean())})
    result={'method':'Non-exhaustive title audit of nominal headphone category. Flag only explicit standalone charging-case and single-side replacement titles; bundles including headphones retained. Main recorded cohort is unchanged; exclusion effects are a sensitivity check.',
            'flagged_families':flagged.to_dict('records'),'flagged_reviews':int(flagged.reviews.sum()),
            'core_share':float(flagged.reviews.sum()/p.reviews.sum()),
            'sampled_reviews':int(sample.parent_asin.isin(flagged.parent_asin).sum()),'rating_sensitivity':changes}
    (B/'product_scope_audit.json').write_text(json.dumps(result,indent=2))

if __name__=='__main__':main()
