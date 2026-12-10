"""Independent DuckDB audit; not presented as an EC2 cluster execution."""
import json
import time
from pathlib import Path
import duckdb

root=Path(__file__).resolve().parents[1]
c=duckdb.connect()
c.execute("SET memory_limit='2GB'")
c.execute('SET threads=2')
c.execute("SET TimeZone='UTC'")
c.execute("SET temp_directory='tmp/competitorlens_duckdb'")
started=time.monotonic()
c.execute("""CREATE TEMP TABLE clean AS
 WITH joined AS (
  SELECT r.*,m.brand,m.brand_conflict,m.segment FROM read_parquet('data/spark/reviews/*.parquet') r
  JOIN read_parquet('data/competitorlens/headphone_metadata.parquet') m USING(parent_asin)
 ), dedup AS (
  SELECT *,row_number() OVER(PARTITION BY user_id,asin,timestamp,rating,text) AS rn
  FROM joined WHERE rating IN(1,2,3,4,5)
 ), cleaned AS (
  SELECT *,trim(regexp_replace(regexp_replace(coalesce(text,''),'<[^>]*>',' ','g'),'\\s+',' ','g')) AS clean_text
  FROM dedup WHERE rn=1
 ) SELECT parent_asin,brand,brand_conflict,segment,rating,
 extract(year FROM to_timestamp(timestamp/1000.0))::INTEGER AS year
 FROM cleaned WHERE length(clean_text)>=10
""")
summary=c.execute("""SELECT brand,segment,count(*) reviews,count(DISTINCT parent_asin) products,
 sum(CASE WHEN rating<=2 THEN 1 ELSE 0 END) low_star_reviews,avg(rating) mean_rating
 FROM clean WHERE NOT brand_conflict AND brand <> 'Unknown'
 AND brand IN ('TOZO','Soundcore','Samsung','Skullcandy','Sony','JBL')
 AND segment IN ('Wireless in-ear','Wireless over-ear') AND year BETWEEN 2019 AND 2023
 GROUP BY brand,segment ORDER BY segment,brand""").df()
out=root/'output/competitorlens'
out.mkdir(parents=True,exist_ok=True)
summary.to_csv(out/'local_validation_brand_summary.csv',index=False)
record={'engine':'DuckDB independent local check','clean_headphone_rows':c.execute('SELECT count(*) FROM clean').fetchone()[0],
        'brand_resolved_nonconflicting_rows':c.execute("SELECT count(*) FROM clean WHERE NOT brand_conflict AND brand <> 'Unknown'").fetchone()[0],
        'core_rows':int(summary.reviews.sum()),'elapsed_seconds':round(time.monotonic()-started,3)}
(out/'local_validation.json').write_text(json.dumps(record,indent=2))
print(json.dumps(record,indent=2),flush=True)
print(summary.to_string(index=False),flush=True)
