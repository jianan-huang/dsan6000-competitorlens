"""Distributed preparation and reproducible sampling for CompetitorLens."""
import argparse
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlopen

from pyspark import StorageLevel
from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F

BRANDS = ['TOZO', 'Soundcore', 'Samsung', 'Skullcandy', 'Sony', 'JBL']
SEGMENTS = ['Wireless in-ear', 'Wireless over-ear']

def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False))

def export(frame, path):
    rows = [r.asDict() for r in frame.collect()]
    save(path, rows)
    return rows

def main(args):
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    spark = SparkSession.builder.appName('CompetitorLens-brand-comparison').getOrCreate()
    spark.sparkContext.setLogLevel('WARN')
    started = time.monotonic()
    save(output / 'environment.json', {'python': platform.python_version(), 'spark': spark.version,
         'master': spark.sparkContext.master, 'application_id': spark.sparkContext.applicationId})
    raw = spark.read.parquet(args.reviews)
    rating_counts = export(raw.groupBy('rating').count().orderBy('rating'), output / 'input_ratings.json')
    source_rows = sum(r['count'] for r in rating_counts)
    if source_rows != args.expected_reviews:
        raise ValueError(f'Review input count mismatch: {source_rows}')
    meta = spark.read.parquet(args.metadata)
    meta_count = meta.count()
    if meta.groupBy('parent_asin').count().filter(F.col('count') != 1).count():
        raise ValueError('Metadata keys not unique')
    joined = raw.join(F.broadcast(meta), 'parent_asin', 'inner')
    joined_count = joined.count()
    valid = joined.filter(F.col('rating').isin(1., 2., 3., 4., 5.))
    valid = valid.dropDuplicates(['user_id', 'asin', 'timestamp', 'rating', 'text'])
    valid = valid.withColumn('clean_text', F.trim(F.regexp_replace(F.regexp_replace(F.coalesce('text', F.lit('')), '<[^>]*>', ' '), r'\s+', ' ')))
    valid = valid.filter(F.length('clean_text') >= 10)
    valid = valid.withColumn('year', F.year(F.timestamp_millis('timestamp')))
    valid = valid.withColumn('review_id', F.sha2(F.to_json(F.struct('user_id', 'asin', 'timestamp', 'rating', 'text')), 256))
    valid = valid.withColumn('low_star', F.col('rating') <= 2)
    # This is an explicit English-text heuristic, not a language-identification model.
    en_hint = F.lower('clean_text').rlike(r'\b(the|and|is|are|these|this|with|for|my|but|it|was|have|they|not|great|good|sound|headphones|earbuds|excellent|love)\b')
    ascii_share = F.length(F.regexp_replace('clean_text', '[^A-Za-z]', '')) / F.greatest(F.lit(1), F.length(F.regexp_replace('clean_text', r'[^\p{L}]', '')))
    valid = valid.withColumn('english_hint', en_hint & (ascii_share >= .85))
    valid.persist(StorageLevel.DISK_ONLY)
    clean_count = valid.count()
    print(json.dumps({'phase': 'cleaned', 'reviews': clean_count, 'seconds': time.monotonic()-started}), flush=True)
    brand_valid = valid.filter((~F.col('brand_conflict')) & (F.col('brand') != 'Unknown'))
    brand_count = brand_valid.count()
    export(valid.groupBy('segment').agg(F.count('*').alias('reviews'), F.countDistinct('parent_asin').alias('products')), output / 'segments.json')
    core = brand_valid.filter(F.col('brand').isin(BRANDS) & F.col('segment').isin(SEGMENTS) & F.col('year').between(2019, 2023))
    agg = [F.count('*').alias('reviews'), F.countDistinct('parent_asin').alias('products'),
           F.sum(F.col('low_star').cast('long')).alias('low_star_reviews'), F.avg('rating').alias('mean_rating')]
    brand_rows = export(core.groupBy('brand', 'segment').agg(*agg).orderBy('segment', 'brand'), output / 'brand_summary.json')
    export(core.groupBy('brand', 'segment', 'year').agg(*agg).orderBy('segment', 'brand', 'year'), output / 'brand_year.json')
    export(core.groupBy('brand', 'segment', 'rating').count().orderBy('segment', 'brand', 'rating'), output / 'brand_ratings.json')
    export(core.groupBy('brand', 'segment', 'parent_asin', 'product_title').agg(F.count('*').alias('reviews'), F.avg('rating').alias('mean_rating')), output / 'product_summary.json')
    cells = ['brand', 'segment', 'year', 'rating']
    eligible = core.filter('english_hint')
    strata = eligible.groupBy(*cells).count().withColumnRenamed('count', 'population_n')
    # Equal deterministic caps per stratum; inverse inclusion weights retained.
    order = Window.partitionBy(*cells).orderBy(F.xxhash64('review_id', F.lit(6000)), 'review_id')
    sample = eligible.withColumn('_rank', F.row_number().over(order)).filter(F.col('_rank') <= args.per_stratum).drop('_rank')
    sample = sample.join(strata, cells).withColumn('sample_n', F.least(F.col('population_n'), F.lit(args.per_stratum)))
    sample = sample.withColumn('weight', F.col('population_n') / F.col('sample_n'))
    sample = sample.select('review_id', 'parent_asin', 'asin', 'product_title', 'brand', 'segment', 'year', 'rating',
                           'timestamp', 'clean_text', 'title', 'helpful_vote', 'verified_purchase', 'population_n', 'sample_n', 'weight')
    records = sample.orderBy('brand', 'segment', 'year', 'rating', 'review_id').toJSON().collect()
    (output / 'model_sample.jsonl').write_text('\n'.join(records) + '\n')
    strata_rows = export(strata.orderBy(*cells), output / 'sample_strata.json')
    (output / 'query_plan.txt').write_text(core._jdf.queryExecution().toString())
    # Save a reproducible private cohort only when explicitly requested.
    if args.cohort_output:
        valid.drop('user_id').write.mode('errorifexists').parquet(args.cohort_output)
    elapsed = time.monotonic()-started
    metrics = {}
    try:
        base = f'http://127.0.0.1:4040/api/v1/applications/{spark.sparkContext.applicationId}'
        for name in ['executors', 'stages', 'jobs']:
            with urlopen(base + '/' + name, timeout=15) as response:
                metrics[name] = json.load(response)
            save(output / f'spark_{name}.json', metrics[name])
    except Exception as exc:
        save(output / 'metrics_capture_warning.json', {'error_type': type(exc).__name__})
    executor_hosts = sorted({x['hostPort'].split(':')[0] for x in metrics.get('executors', []) if x['id'] != 'driver' and x.get('totalTasks', 0) > 0})
    summary = {'status': 'complete', 'execution_mode': 'ec2_cluster', 'completed_utc': datetime.now(timezone.utc).isoformat(),
        'application_id': spark.sparkContext.applicationId, 'spark_version': spark.version,
        'source_review_rows': source_rows, 'headphone_metadata_rows': meta_count,
        'headphone_raw_joined_rows': joined_count, 'headphone_clean_rows': clean_count,
        'brand_resolved_nonconflicting_rows': brand_count, 'core_rows': sum(x['reviews'] for x in brand_rows),
        'sample_rows': len(records), 'sample_population_rows': sum(x['population_n'] for x in strata_rows),
        'sample_per_stratum_cap': args.per_stratum, 'sample_seed': 6000, 'brands': BRANDS, 'segments': SEGMENTS,
        'period': '2019–2023; available observations only', 'elapsed_seconds': round(elapsed, 3),
        'executor_hosts_with_tasks': executor_hosts,
        'interpretation': 'Full rating statistics cover the cleaned core. NLP results use a weighted English-heuristic sample; they are model-derived and are not measured failure rates.'}
    save(output / 'run_summary.json', summary)
    print(json.dumps(summary, indent=2), flush=True)
    valid.unpersist()
    spark.stop()

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--reviews', required=True)
    p.add_argument('--metadata', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--expected-reviews', type=int, default=43886944)
    p.add_argument('--per-stratum', type=int, default=18)
    p.add_argument('--cohort-output')
    main(p.parse_args())
