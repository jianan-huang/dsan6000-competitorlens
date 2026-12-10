"""Author a Quarto manuscript from the single, verified analysis dataset."""
import json
import re
import shutil
from pathlib import Path
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'output/competitorlens'
F=BASE/'final'
SOURCE=ROOT/'competitorlens/report'
REPO='https://github.com/jianan-huang/dsan6000-competitorlens'

def table(headers,rows):
    return '| '+' | '.join(headers)+' |\n| '+' | '.join(['---']*len(headers))+' |\n'+'\n'.join('| '+' | '.join(str(v) for v in row)+' |' for row in rows)

def main():
    d=json.loads((F/'data.json').read_text());run=json.loads((BASE/'cluster/run_summary.json').read_text())
    nlp=json.loads((BASE/'nlp/nlp_summary.json').read_text());ev=json.loads((F/'evaluation.json').read_text())
    cost=json.loads((BASE/'cloud/cost_summary.json').read_text())
    b=pd.DataFrame(d['brand_summary']);a=pd.DataFrame(d['aspect_summary']);mix=pd.DataFrame(d['product_mix_sensitivity'])
    inear=b[b.segment.eq('Wireless in-ear')].sort_values('reviews',ascending=False)
    sensitivity=inear.merge(mix,on=['brand','segment'],suffixes=('','_s'))
    sensitivity['gap']=(sensitivity.mean_rating-sensitivity.product_equal_mean_rating).abs()
    largest=sensitivity.sort_values('gap',ascending=False).iloc[0]
    source_rows=f"{run['source_review_rows']:,}";clean=f"{run['headphone_clean_rows']:,}";core=f"{run['core_rows']:,}";sample=f"{nlp['reviews']:,}"
    abstract=f'''Product managers use customer reviews to understand competing products, but an overall star rating provides limited detail about the experiences behind it. Reading large volumes manually also makes it difficult to compare brands consistently and to preserve the evidence supporting a product recommendation. This project develops CompetitorLens, a working research prototype for comparing headphone brands and inspecting the review passages behind an apparent opportunity.

The data pipeline starts with {source_rows} Amazon Electronics reviews and a product metadata source containing 1,610,012 records. A Spark cluster with one master and three workers joins the review input to recovered headphone metadata, removes duplicate and unusable records, and produces {clean} cleaned headphone reviews. The detailed study includes {core} reviews for six selected brands across wireless in-ear and over-ear segments during 2019–2023. Product identifiers remain available for auditing product mix, while the main interface compares brands within a segment. The distributed pipeline completes in {run['elapsed_seconds']/60:.2f} minutes.

For text analysis, the system uses a reproducible sample of {sample} reviews, stratified by brand, segment, year and rating. Inverse sampling weights restore the eligible stratum proportions. Explicit phrase rules identify candidate experience aspects. A pretrained DeBERTa model estimates sentiment toward those aspects on bounded passages. E5 embeddings support semantic retrieval, with TF-IDF serving as a lexical comparison. Models run on an EC2 CPU instance and make no paid model API calls. Evaluation separates authored compatibility diagnostics from an assistant-reviewed pilot of real review passages. Across ten retrieval questions, E5 Precision@5 is 68%, compared with 40% for TF-IDF. Sentiment agreement on 60 real passages is 58.3%, exposing substantial limitations for automated brand comparisons.

The prototype lets a researcher select brands, compare aspect feedback, inspect source text and export an evidence brief. It also presents proposed product experiments linked to observed feedback. Differences in review coverage, product composition and model errors limit the strength of the comparisons. Product-resampling ranges describe sampling variation but do not include classification error or reviewer selection bias. The data are historical, and review feedback does not establish current product quality, market share or hardware failure rates. CompetitorLens therefore supports the selection of questions for further user research and engineering investigation. It demonstrates a reproducible path from distributed data preparation to an evidence-based product research workflow.'''
    words=len(re.findall(r"\b[\w'-]+\b",abstract))
    if not 300<=words<=500:raise ValueError(f'Abstract length {words}')
    coverage=table(['Brand','Valid reviews','Product families','Mean rating','1–2-star share'],[(r.brand,f'{r.reviews:,}',r.products,f'{r.mean_rating:.2f}',f'{r.low_star_reviews/r.reviews:.1%}') for r in inear.itertuples()])
    results=[]
    for aspect,g in a[(a.segment=='Wireless in-ear')&(a.sample_mentions>=30)].groupby('aspect'):
        lo=g.loc[g.negative_share.idxmin()];hi=g.loc[g.negative_share.idxmax()]
        results.append((aspect,f'{lo.brand}: {lo.negative_share:.1%}',f'{hi.brand}: {hi.negative_share:.1%}',f'{lo.sample_mentions} / {hi.sample_mentions}'))
    aspects=table(['Aspect','Lowest estimated share','Highest estimated share','Sample mentions, low / high'],results)
    opportunities='\n\n'.join(f"## {o['title']}\n\n{o['description']} {o['scope']}. This is a proposed investigation, not a validated feature requirement. **Next validation:** {o['validation']}" for o in d['opportunities'])
    evidence=[]
    for o in d['opportunities'][:2]:
        e=next(x for x in d['evidence'] if x['aspect']==o['aspect'] and x['segment']==o['segment'] and x['brand'] in o['brands'] and x['sentiment'] in ['negative','mixed'])
        excerpt=' '.join(e['text'].split()[:55])
        evidence.append(f"> {excerpt}\n\nSource: {e['brand']}, {e['rating']}/5, {e['year']}, product `{e['parent_asin']}`, review `{e['review_id'][:16]}`. The excerpt is illustrative and was selected from the model sample.")
    body=f'''# Introduction

CompetitorLens is an **Industry Track** project completed individually by Jianan Huang. Its target user is a product manager preparing competitor research or deciding which customer experience deserves further investigation. The research questions are: Which experience aspects differ across selected brands? Which problems appear across several brands? What small product or user-research experiment could test an improvement hypothesis?

The output is a working evidence workbench. A researcher selects a headphone segment and brands, inspects an aspect comparison, opens the supporting passages and exports a brief. Each proposed opportunity retains its scope and source evidence. Automated sentiment is explicitly experimental; the working product centers on traceable retrieval and human inspection. The prototype is an offline case study of a workflow that could later ingest new reviews. It does not monitor the current market.

# Data and scope

The [Amazon Reviews 2023 dataset](https://amazon-reviews-2023.github.io/) supplies review text, numeric ratings, timestamps and product identifiers, together with product metadata. The complete local Electronics review source contains {source_rows} records. Its decompressed JSONL is 21.06 GiB, compared with 7.6 GiB reported RAM on one EC2 instance. Prepared review Parquet files total approximately 8.25 GiB. These comparisons establish dataset scale; they do not measure the minimum memory of an optimized streaming implementation.

The original metadata file contains 1,610,012 records. Recovery of titles, categories, store names and `details.Brand` identifies 56,048 headphone product families. The category filter narrows scope to nominal headphone branches, but those labels do not perfectly exclude accessories. A non-exhaustive title audit found five explicit standalone charging-case or single-side replacement families, totaling 42 core reviews (0.012%). None appears in the NLP sample. Removing those families changes the affected review-weighted brand means by less than 0.001 stars; their effect on equal-product means is recorded separately. Bundles that include headphones remain in scope. Brand names follow an explicit alias dictionary, including a combined Soundcore/Anker label. Conflicting brand fields and unresolved brands are excluded from brand comparisons. The full cleaned headphone cohort retains these exclusions separately so their effect is visible.

The primary comparison uses six brands: TOZO, Soundcore, Samsung, Skullcandy, Sony and JBL. Coverage checks established that each has usable wireless in-ear data in the study period. Over-ear comparisons appear only when a brand has at least 1,000 valid core reviews. A brand with no eligible product type is not displayed as a competitor in that segment. The classification uses category paths and explicit connection words in titles, so uncertain product types remain separate. In-ear products can still differ in form and intended use, including neckband and true-wireless designs.

![Cleaned wireless in-ear review coverage, 2019–2023. Counts describe this dataset and are not sales or market shares.](figures/brand_coverage.png){{#fig-coverage width=95%}}

{coverage}

# Distributed data preparation

The cloud run uses four existing Linux `t3.large` EC2 instances in one Availability Zone. Each provides two vCPUs and 8 GiB nominal RAM. One node hosts the Spark master and driver; three workers each provide a two-core executor with 4 GiB executor heap. The driver receives 3 GiB, with 96 shuffle partitions and adaptive query execution. The Spark version is {run['spark_version']}.

Prepared review input resides in S3. Recovered headphone metadata is staged separately with its provenance. The Spark job scans the complete review input, joins the headphone index, retains ratings 1–5, removes duplicates using reviewer, item, timestamp, rating and raw-text fields, normalizes markup and whitespace, and removes texts shorter than ten characters. It persists the cleaned cohort to worker-local disk for subsequent aggregates. Only compact summaries and the model sample return to the driver. The full cleaned review corpus is not collected into driver memory.

The run produces {run['headphone_raw_joined_rows']:,} joined raw headphone reviews, {clean} cleaned reviews, and {core} core brand/segment/time observations. The cleaned cohort with resolved, nonconflicting brands contains {run['brand_resolved_nonconflicting_rows']:,} reviews. A separate DuckDB implementation on the local prepared inputs reproduces all three principal counts exactly. This independent check is recorded as local validation and is not substituted for the EC2 execution.

The measured distributed pipeline takes {run['elapsed_seconds']:.2f} seconds, excluding instance startup, dependency installation and subsequent NLP. Spark metrics confirm tasks on all three worker hosts. The event log and saved job, stage and executor records accompany the reproducibility package.

![Completed task counts from the new EC2 Spark execution.](figures/worker_tasks.png){{#fig-workers width=85%}}

# Text analysis and evaluation design

## Sample and counting units

The text-model sample contains {sample} reviews from an eligible population of {run['sample_population_rows']:,} core reviews passing an explicit English-text heuristic. This heuristic uses common English words and a high Latin-letter fraction; it is not a validated language-identification model. Sampling uses brand, segment, year and star-rating strata. Within each stratum, the job selects at most 18 reviews using a fixed hash seed. Each observation retains its population count, sample count and inverse-inclusion weight. This design increases coverage of less frequent ratings while preserving eligible proportions in weighted estimates.

A review can mention several aspects. Repeated mentions of one aspect count once at the review-aspect level. The headline percentage divides the weighted count of aspect-mentioned sampled reviews containing at least one negative passage by the weighted count mentioning that aspect. Mixed positive/negative feedback contributes to the numerator. Neutral and uncertain judgments remain in the denominator. A different measure, the share of the eligible sample population mentioning negative aspect feedback, supports opportunity screening. Neither measure is a hardware failure rate.

## Models and evidence selection

Explicit phrase rules identify Sound, Comfort, Connection, Battery and Calls candidates. A pretrained [DeBERTa aspect-sentiment model](https://huggingface.co/yangheng/deberta-v3-base-absa-v1.1) then predicts sentiment given a passage and aspect target. The model is used for inference; this project does not claim to have trained it. Sentences and long passages are bounded, with at most ten retained passages per review and two candidate passages per aspect. Inputs are truncated at 192 model tokens. Predictions below 0.60 maximum probability receive an uncertain label. These probabilities are model scores rather than calibrated correctness probabilities.

The [E5-small-v2 model](https://huggingface.co/intfloat/e5-small-v2) encodes review passages and research questions into 384-dimensional vectors. The implementation uses the model's query/passage prefixes, masked mean pooling, vector normalization and cosine ranking. TF-IDF over unigrams and bigrams provides a lexical retrieval baseline on the same passage corpus. Retrieval removes repeated review IDs from the top results. The local FastAPI application encodes a new query only; bulk embeddings and sentiment outputs are precomputed on the EC2 CPU instance.

The cloud NLP run processes {nlp['passages']:,} passages and {nlp['aspect_pairs']:,} aspect-passage pairs. Embedding and sentiment phases take {nlp['embedding_seconds']/60:.2f} and {nlp['absa_seconds']/60:.2f} minutes, respectively. Paid model API calls total zero.

## Validation and uncertainty

Ten authored diagnostic examples check loading, label mapping and aspect-sensitive behavior. They are synthetic compatibility checks, not real-review accuracy. A separate pilot checks {ev['sentiment']['n']} real aspect-passage examples, sampled equally across the five aspects, with assistant-authored reference labels. This pilot score is not weighted to the population aspect frequencies. The reference file records that provenance and remains available for human review. Against these exploratory labels, the model's accuracy is {ev['sentiment']['accuracy']:.1%} and macro F1 is {ev['sentiment']['macro_f1']:.3f}. Macro F1 averages over the three reference classes; uncertain predictions count as accuracy errors. Six of the 60 predictions abstain. These scores do not establish independent human-validated performance. The pilot does not support using the sentiment matrix as an automated brand-ranking decision system.

Retrieval evaluation uses {ev['retrieval']['questions']} predefined research questions with top-five relevance judgments. Semantic Precision@5 is {ev['retrieval']['semantic_precision_at_5']:.1%}, compared with {ev['retrieval']['tfidf_precision_at_5']:.1%} for TF-IDF. Relevance labels also come from an assistant-reviewed pilot. A passage must support the requested experience and stance, including essential compound facets or context. Opposite-polarity evidence, generic fragments and missing required context score zero. This strict definition is retained with the annotations. Queries, passages, judgments and disagreement examples are included so a reviewer can inspect the comparison. No tuning uses the evaluation judgments.

Error inspection exposes both candidate-rule and classifier problems. The phrase “fit the case” concerns a charging case, while “Quiet Comfort 45” is a product name; both were labeled positive for wearing comfort despite neutral pilot references. The factual specification “bluetooth 5.0” was labeled positive for connection. Three negative fit statements were also labeled positive. This combination shows that model confidence and surface aspect words are insufficient safeguards. The interface therefore displays a prominent experimental-output notice and keeps source inspection central. A responsible next deployment step would retain retrieval assistance while requiring human verification of sentiment-derived comparisons.

Exploratory intervals resample product families 400 times with a fixed seed and retain the 2.5th and 97.5th percentiles. These intervals describe variation under product resampling of this sample. They do not cover model error, incomplete phrase rules, source selection bias or every feature of the stratified design. Sparse cells are marked limited in the interface.

\\newpage

# Results

## Aspect comparisons

![Weighted negative-feedback shares among sampled reviews mentioning each aspect, wireless in-ear segment. Mixed feedback counts as containing negative feedback.](figures/aspect_heatmap.png){{#fig-aspects width=100%}}

{aspects}

Because pilot agreement is only 58.3%, these numerical outputs are an inspection aid rather than validated evidence that one brand outperforms another. The table reports the lowest and highest model-derived estimates for each aspect only where at least 30 sampled reviews mention it. It is a description of sampled review feedback. Brand rankings remain conditional on the observed products, time distribution, candidate rules and model judgments. The interface exposes the underlying sample size and product-resampling interval rather than presenting one overall quality score.

\\newpage

## Product mix sensitivity

For {largest.brand}, the review-weighted mean rating is {largest.mean_rating:.2f}, while giving each observed product family equal weight yields {largest.product_equal_mean_rating:.2f}. The absolute difference is {largest.gap:.2f} stars. This illustrates why a high-volume product can materially influence a brand summary. Equal product weighting answers a different question and is a sensitivity analysis rather than a correction to a known truth. The analysis package also reports common-year standardized ratings to inspect review-timing effects.

![Review-weighted and equal-product mean ratings for the same wireless in-ear cohort. Both use a 1–5-star scale.](figures/product_mix.png){{#fig-mix width=100%}}

## Inspectable evidence

{(chr(10)*2).join(evidence)}

These excerpts support investigation of specific experiences. They cannot verify a root cause, determine a defect's frequency among all owners or establish that a proposed feature would solve it.

# Product prototype and opportunities

The [interactive demo](../demo/) supports product-type and brand filters, aspect-cell selection, an evidence inspector, research queries and HTML brief export. The hosted static version supports cached semantic query examples and labels other searches as keyword search. The local FastAPI version supports arbitrary E5 semantic queries. Both present the same saved comparison data. An exported brief includes the chosen scope, model-derived estimates, source passages and proposed validation steps.

{opportunities}

# Cost and practical deployment

The workflow reuses existing EC2 instances, S3 input and gp3 volumes. Three workers stop immediately after Spark processing. The remaining node runs CPU NLP and then stops. Time-bound shutdown protection prevents an unattended four-node session from continuing indefinitely. The measured instance-time calculation gives a conservative runtime estimate of **US${cost['runtime_conservative_usd']:.3f}**, including base EC2, public IPv4 and a deliberately conservative CPU-credit allowance. This is an estimate from observed timing, not a reconciled AWS bill. Existing 160 GiB gp3 storage is approximately US$0.43 per day at the stated price assumption and continues while volumes are retained. Storage, requests and any unrelated historical spending are separate from the runtime figure.

The [AWS CPU-credit documentation](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/burstable-performance-instances-unlimited-mode-concepts.html) and [IPv4 pricing](https://aws.amazon.com/vpc/pricing/) supply the unit prices used in the calculation. No paid generative-model endpoint or GPU instance is required. The Demo, report and presentation can run from downloaded results after cloud instances stop.

# Limitations and next steps

The data end in 2023 and do not support claims about today's product range. Amazon reviewers are self-selected, and incentives or unverifiable reviews may affect the text. Store-derived brand names and title-derived wireless labels introduce metadata uncertainty. Product families may combine variants or hardware revisions. Brand comparisons are observational and reflect the available product mix. Aspect phrase rules miss implicit descriptions and can match irrelevant senses. Bounded passages may omit later context, and confidence thresholds do not establish calibration.

The immediate next step is a human-reviewed annotation set spanning brands, aspects and difficult language cases. That set should guide candidate-rule coverage, threshold calibration and independent retrieval evaluation. A larger product study should match competing product positions and use verified historical specifications where available. Product opportunities should progress through interviews, usability tasks or engineering reproduction before roadmap commitments. A future ingestion process can reuse the schemas and distributed preparation while keeping source timestamps and model versions explicit.

# Data and code availability

A [PDF version](index.pdf) accompanies this manuscript. The [project repository]({REPO}) contains the processing code, report source, curated results, Demo and presentation. A coding assistant helped implement the software, create artifacts and author the exploratory reference judgments. Full source data remain available from the original dataset publisher. The project does not upload the raw Electronics archive or cloud credentials. Local reproduction instructions distinguish the EC2 Spark run, the EC2 CPU NLP stage, the independent local audit and the local presentation build. An optional local backend provides semantic search without keeping EC2 running.

# References

- Amazon Reviews 2023, McAuley Lab. [Dataset and schema](https://amazon-reviews-2023.github.io/).
- Wang et al. Text Embeddings by Weakly-Supervised Contrastive Pre-training. [E5 model card](https://huggingface.co/intfloat/e5-small-v2).
- Yang, Zhang and Li. PyABSA: A Modularized Framework for Reproducible Aspect-based Sentiment Analysis. [Model and citation](https://huggingface.co/yangheng/deberta-v3-base-absa-v1.1).
- DSAN 6000. [Final-project requirements](https://jjacobs.me/dsan6000/final-project/index.html).
- Amazon Web Services. [EC2 CPU credits](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/burstable-performance-instances-unlimited-mode-concepts.html), [public IPv4](https://aws.amazon.com/vpc/pricing/) and [EBS pricing](https://aws.amazon.com/ebs/pricing/).
'''
    SOURCE.mkdir(parents=True,exist_ok=True)
    shutil.copytree(F/'figures',SOURCE/'figures',dirs_exist_ok=True)
    yaml='''project:
  type: manuscript
  output-dir: ../../output/competitorlens/final/report
manuscript:
  article: index.qmd
  code-links:
    - text: Project code
      href: https://github.com/jianan-huang/dsan6000-competitorlens
format:
  html:
    toc: true
    number-sections: true
    css: style.css
    embed-resources: true
  pdf:
    pdf-engine: tectonic
    keep-tex: false
    documentclass: article
    papersize: letter
    fontsize: 10pt
    geometry:
      - margin=0.85in
    colorlinks: true
    toc: false
    number-sections: true
execute:
  enabled: false
'''
    (SOURCE/'_quarto.yml').write_text(yaml)
    header='---\ntitle: "CompetitorLens: Comparing Headphone Brands with Review Evidence"\nauthor:\n  - name: Jianan Huang\n    affiliation: Georgetown University\ndate: 2026-12-09\nabstract: |\n'+''.join('  '+line+'\n' for line in abstract.splitlines())+'\n---\n\n'
    (SOURCE/'index.qmd').write_text(header+body)
    (SOURCE/'style.css').write_text('body{color:#162238;font-family:Georgia,serif;font-size:17px;line-height:1.65}h1,h2,h3,.quarto-title,.sidebar{font-family:"Helvetica Neue",Arial,sans-serif}h1,h2{color:#125c57}a{color:#007c73}.quarto-title h1{font-size:2.2rem}.abstract{font-size:1rem}figure img{max-width:100%}table{font-size:.87rem}blockquote{border-left:3px solid #19867b;padding-left:1.1rem;color:#334155}main{max-width:1050px}.quarto-title-meta{font-family:Arial,sans-serif}')
    save={'abstract_words':words,'body_words':len(re.findall(r"\b[\w'-]+\b",body)),'source':str(SOURCE/'index.qmd')}
    (F/'report_build.json').write_text(json.dumps(save,indent=2));print(json.dumps(save))

if __name__=='__main__':main()
