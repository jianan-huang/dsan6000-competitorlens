#!/usr/bin/env bash
set -euo pipefail
cd /home/ubuntu/dsan6000-final
SPARK_ROOT=/home/ubuntu/spark-4.3.0-bin-hadoop3
DRIVER_PYTHON=/home/ubuntu/.local/share/uv/python/cpython-3.12.14-linux-x86_64-gnu/bin/python3.12
MASTER_IP=172.31.37.222
RUN_ID="${RUN_ID:-competitorlens-$(date -u +%Y%m%dT%H%M%SZ)}"
export PYSPARK_DRIVER_PYTHON="$DRIVER_PYTHON"
export PYSPARK_PYTHON="$DRIVER_PYTHON"
mkdir -p events runs logs
exec "$SPARK_ROOT/bin/spark-submit" --master "spark://$MASTER_IP:7077" \
 --driver-memory 3g --executor-memory 4g --executor-cores 2 --total-executor-cores 6 \
 --packages org.apache.hadoop:hadoop-aws:3.5.0 \
 --conf "spark.pyspark.driver.python=$DRIVER_PYTHON" --conf "spark.pyspark.python=$DRIVER_PYTHON" \
 --conf "spark.driver.host=$MASTER_IP" --conf spark.sql.shuffle.partitions=96 \
 --conf spark.sql.adaptive.enabled=true --conf spark.eventLog.enabled=true \
 --conf "spark.eventLog.dir=file://$PWD/events" --conf spark.eventLog.compress=false \
 --conf spark.network.timeout=300s --conf spark.executor.heartbeatInterval=30s \
 competitorlens/spark_pipeline.py \
 --reviews 's3a://dsan6000-jh2629/final-project/amazon-electronics/input/v1/reviews/*.parquet' \
 --metadata 's3a://dsan6000-jh2629/final-project/competitorlens/input/v2/headphone_metadata.parquet' \
 --output "runs/$RUN_ID" --per-stratum 18
