"""Convert the complete Electronics JSONL sources to bounded-size Parquet files."""

import argparse
import gzip
import json
import time
import uuid
from pathlib import Path

import orjson
import pyarrow as pa
import pyarrow.parquet as pq


REVIEW_SCHEMA = pa.schema([
    ("rating", pa.float64()),
    ("title", pa.string()),
    ("text", pa.string()),
    ("asin", pa.string()),
    ("parent_asin", pa.string()),
    ("user_id", pa.string()),
    ("timestamp", pa.int64()),
    ("helpful_vote", pa.int64()),
    ("verified_purchase", pa.bool_()),
])
META_SCHEMA = pa.schema([
    ("parent_asin", pa.string()),
    ("category", pa.string()),
])


def convert(source, destination, schema, rows_per_file, metadata=False):
    manifest_file = destination / "manifest.json"
    if manifest_file.exists():
        manifest = json.loads(manifest_file.read_text())
        if manifest["source_bytes"] != source.stat().st_size:
            raise ValueError("The source file changed since the cached conversion")
        return manifest
    temporary = destination.with_name(destination.name + ".staging-" + uuid.uuid4().hex[:8])
    temporary.mkdir(parents=True)
    buffer, files = [], []
    records = decompressed_bytes = 0
    started = time.monotonic()

    def write_part():
        part = temporary / f"part-{len(files):05d}.parquet"
        table = pa.Table.from_pylist(buffer, schema=schema)
        pq.write_table(table, part, compression="snappy", row_group_size=64_000)
        files.append({"file": part.name, "rows": len(buffer), "bytes": part.stat().st_size})
        buffer.clear()

    with gzip.open(source, "rb") as stream:
        for line in stream:
            decompressed_bytes += len(line)
            row = orjson.loads(line)
            if metadata:
                categories = row.get("categories") or []
                category = categories[1] if len(categories) > 1 and categories[0] == "Electronics" else "Unclassified / other root"
                record = {"parent_asin": row.get("parent_asin"), "category": category}
            else:
                record = {field.name: row.get(field.name) for field in schema}
            buffer.append(record)
            records += 1
            if len(buffer) >= rows_per_file:
                write_part()
            if records % 2_000_000 == 0:
                print(f"{source.name}: {records:,} rows converted in {time.monotonic()-started:.0f}s", flush=True)
    if buffer:
        write_part()
    manifest = {
        "source": source.name,
        "source_bytes": source.stat().st_size,
        "decompressed_bytes": decompressed_bytes,
        "records": records,
        "files": files,
        "parquet_bytes": sum(item["bytes"] for item in files),
        "conversion_seconds": round(time.monotonic() - started, 2),
        "transformations": "Field selection and product category extraction. Reviews retain raw text and all ratings.",
    }
    (temporary / "manifest.json").write_text(json.dumps(manifest, indent=2))
    temporary.rename(destination)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output", type=Path, default=Path("data/spark"))
    parser.add_argument("--rows-per-file", type=int, default=250_000)
    args = parser.parse_args()
    if args.rows_per_file < 1:
        parser.error("--rows-per-file must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    reviews = convert(args.raw_dir / "Electronics.jsonl.gz", args.output / "reviews", REVIEW_SCHEMA, args.rows_per_file)
    metadata = convert(args.raw_dir / "meta_Electronics.jsonl.gz", args.output / "metadata", META_SCHEMA, args.rows_per_file, metadata=True)
    print(json.dumps({"reviews": {k:v for k,v in reviews.items() if k != "files"}, "metadata": {k:v for k,v in metadata.items() if k != "files"}}, indent=2), flush=True)


if __name__ == "__main__":
    main()
