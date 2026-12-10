# CompetitorLens

**Jianan Huang · DSAN 6000 · Individual project · Industry Track**

A working competitor-research prototype for headphone product managers. Select a product type and brands, compare model-derived experience feedback, inspect original review passages, and export a research brief with proposed validation tasks.

## Open the deliverables

- [Report](https://jianan-huang.github.io/dsan6000-competitorlens/report/)
- [Interactive demo](https://jianan-huang.github.io/dsan6000-competitorlens/demo/)
- [HTML presentation](https://jianan-huang.github.io/dsan6000-competitorlens/slides/)
- [Speaker notes](https://jianan-huang.github.io/dsan6000-competitorlens/slides/speaker_notes.html)

The seven-slide presentation targets **4 minutes 15 seconds**, including a short demonstration. Arrow keys navigate; **N** opens notes. The slide PDF is a backup.

The hosted demo supports saved E5 semantic query examples. Other hosted queries use explicitly labeled keyword search. The optional local backend provides arbitrary E5 semantic queries without a running EC2 instance. Original text is shown as source evidence; no generative model writes or alters review quotations.

## Scope and counting units

| Stage | Observations |
|---|---:|
| Full Electronics input | 43,886,944 reviews |
| Recovered headphone metadata | 56,048 product families |
| Cleaned headphone cohort | 3,009,990 reviews |
| Six-brand study, 2019–2023 | 352,841 reviews |
| English-heuristic eligible population | 334,857 reviews |
| Stratified NLP sample | 4,760 reviews |
| Embedded passages | 14,432 passages |
| Aspect sentiment inference | 9,211 aspect-passage pairs |

Brands: TOZO, Soundcore (including the explicit Anker alias), Samsung, Skullcandy, Sony, JBL. Compare within wireless in-ear or wireless over-ear segments. Brands need 1,000 core reviews to appear in a segment. A non-exhaustive title audit found five standalone charging-case or single-side replacement families (42 core reviews); none was sampled for NLP. Their rating effects are retained as a sensitivity check rather than silently changing the recorded cohort.

Star-rating summaries use the complete valid study cohort. Aspect percentages use inverse-stratum-weighted sampled reviews that mention an aspect. A review-aspect counts once; mixed feedback counts as containing negative feedback. These are historical review-feedback estimates, not measured defect rates, market shares or current product-quality rankings.

## Architecture and cost controls

The recorded run used four existing `t3.large` instances: one Spark master/driver and three two-core workers. Spark 4.3.0 scanned S3 Parquet input, joined headphone metadata, cleaned and deduplicated reviews, aggregated results, and produced a deterministic sample. All three workers executed tasks. The distributed pipeline took **412.69 seconds**, excluding startup and NLP. Workers were stopped after Spark; the master ran CPU NLP and was then stopped. A separate time-bound shutdown guard limited unattended runtime.

Explicit phrase rules select aspect candidates. `yangheng/deberta-v3-base-absa-v1.1` predicts passage-aspect sentiment; `intfloat/e5-small-v2` supplies 384-dimensional retrieval embeddings. There is no fine-tuning, GPU or paid model API. TF-IDF is the retrieval baseline. In an explicitly assistant-reviewed exploratory pilot, retrieval Precision@5 was 68% for E5 and 40% for TF-IDF. Sentiment agreement was only 58.3% (60 passages); the interface labels those outputs experimental and requires source verification. These are not independent human benchmark scores. Model revision hashes are pinned in the source and recorded with the cloud environment. Saved cost calculations are estimates from instance timing and public prices, not an AWS invoice; retained EBS storage continues to cost money while instances are stopped.

## Run locally from the saved results

Use Python 3.12. From the repository root:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt -r competitorlens/requirements.txt
./start_demo.sh
```

Open `http://127.0.0.1:8765`. The first arbitrary semantic query loads E5; it may download the free model if it is not cached. The static demo also opens directly from `output/competitorlens/final/demo/index.html`. Report and slides are linked from the local server.

## Reproduce the analysis

Full input archives are supplied by [Amazon Reviews 2023](https://amazon-reviews-2023.github.io/), not included in this repository. Obtain the Electronics reviews and metadata and place them at `data/raw/Electronics.jsonl.gz` and `data/raw/meta_Electronics.jsonl.gz`. The decompressed review source is about 21.06 GiB, larger than the recorded 7.6 GiB RAM on one cluster node. This comparison establishes scale, not the minimum memory of an optimized streaming reader.

1. Run `prepare_spark_inputs.py` to create bounded Parquet parts; run `competitorlens/prepare_metadata.py` to recover product type and brand fields. Retain their manifests.
2. Stage those inputs in your own S3 bucket. Configure your own EC2 instance roles and existing Spark cluster. Adapt the explicit paths and private addresses in `competitorlens/run_cluster.sh`; the recorded script documents the original run. Keep master and worker Python versions identical. Optional SSH helpers read the key path from `COMPETITORLENS_SSH_KEY` (default `~/.ssh/dsan6000.pem`). Never place AWS keys or an SSH private key in the repository.
3. Run `competitorlens/spark_pipeline.py` using `spark-submit` as documented in the launch script. Copy its output directory to `output/competitorlens/cluster`. The original new run is `app-20261210035714-0000`.
4. On the EC2 CPU node, install the NLP requirements and run:

   ```bash
   python -u competitorlens/nlp_pipeline.py --sample runs/RUN_ID/model_sample.jsonl --output runs/competitorlens-nlp --threads 2 --batch-size 8 --max-seconds 9000
   ```

5. Download the completed NLP directory to `output/competitorlens/nlp`; verify `nlp_summary.json` says `complete`. Stop the EC2 instances. Preserve run logs and shutdown evidence.
6. Run `.venv/bin/python competitorlens/finalize_analysis.py`, then `.venv/bin/python competitorlens/evaluate.py`. The saved assistant-authored pilot references are exploratory and must not be presented as an independent human benchmark. New data or sampling requires new labels.
7. Run `.venv/bin/python competitorlens/build_report.py`, then `.venv/bin/python competitorlens/render_report.py`. The renderer builds the manuscript website and the same QMD as a standalone Quarto article PDF, avoiding a Quarto 1.6.40 manuscript/Tectonic bundle-path issue. Quarto 1.6.40 and the Tectonic PDF engine were used for the delivered manuscript.
8. Start the demo, inspect it in a browser, and capture `output/competitorlens/final/demo-screenshot.jpg`. Run `.venv/bin/python competitorlens/build_slides.py`. The presentation uses that actual screenshot and the saved result figures.

`competitorlens/validate_locally.py` independently audits the principal counts using bounded-memory DuckDB. It is a cross-check of the EC2 run. Retained results and annotations make the analysis reviewable without paying to rerun the cluster.

## Interpretation and assistance

Aspect rules miss implicit mentions; models can misread negation, mixed sentiment and irrelevant word senses. The English heuristic is not a validated language model. Product-family resampling intervals do not include classification error or review-selection bias. Product mix, variants, time and customer selection can explain brand differences.

A coding assistant helped implement the software, produce analysis artifacts, and author the small pilot reference judgments. Those judgments are explicitly identified in the report and saved annotations. Human review and user interviews remain necessary before a product-roadmap decision. The proposed experiments are hypotheses, not validated customer requirements.

Review data and pretrained models remain subject to their original terms. This project does not redistribute complete raw archives, private reviewer identifiers or cloud credentials. Hash identifiers and product-family identifiers preserve evidence traceability in the curated demo.
