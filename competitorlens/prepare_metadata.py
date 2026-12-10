"""Recover headphone brands and product segments from the original metadata."""
import gzip
import json
import re
import time
from pathlib import Path

import orjson
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'data' / 'competitorlens'
OUT.mkdir(parents=True, exist_ok=True)

ALIASES = {
    'tozo': 'TOZO', 'sony': 'Sony', 'jbl': 'JBL', 'samsung': 'Samsung',
    'bose': 'Bose', 'apple': 'Apple', 'beats': 'Beats', 'beats by dr. dre': 'Beats',
    'skullcandy': 'Skullcandy', 'sennheiser': 'Sennheiser', 'panasonic': 'Panasonic',
    'soundpeats': 'SoundPEATS', 'soundcore': 'Soundcore', 'anker': 'Soundcore',
    'anker soundcore': 'Soundcore', 'jlab': 'JLab', 'jlab audio': 'JLab',
    'tagry': 'TAGRY', 'occiam': 'Occiam', 'senso': 'Senso', 'otium': 'Otium',
    'iluv': 'iLuv', 'oneodio': 'OneOdio', 'zihnic': 'Zihnic', 'ijoy': 'iJoy',
}

def canonical(value):
    value = re.sub(r'\s+', ' ', str(value or '')).strip()
    value = re.sub(r'^Visit the | Store$', '', value, flags=re.I).strip()
    if value.lower() in ('', 'generic', 'unknown', 'unbranded', 'n/a'):
        return None
    return ALIASES.get(value.casefold(), value)

def segment(title, path):
    low = title.lower()
    form = ('In-ear' if 'Earbud Headphones' in path else
            'Over-ear' if 'Over-Ear Headphones' in path else
            'On-ear' if 'On-Ear Headphones' in path else 'Uncertain')
    connection = ('Wireless' if re.search(r'\b(?:wireless|bluetooth)\b', low) else
                  'Wired' if re.search(r'\b(?:wired|corded|3\.5mm|lightning|usb-c)\b', low) else 'Uncertain')
    return form, connection, f'{connection} {form.lower()}' if form != 'Uncertain' and connection != 'Uncertain' else 'Uncertain'

def main():
    rows = []
    started = time.monotonic()
    scanned = 0
    for line in gzip.open(ROOT / 'data/raw/meta_Electronics.jsonl.gz', 'rb'):
        scanned += 1
        r = orjson.loads(line)
        categories = r.get('categories') or []
        path = ' > '.join(str(c) for c in categories)
        if ' > Headphones & Earbuds' not in path:
            continue
        title = str(r.get('title') or '')
        details = r.get('details') or {}
        detail_brand = canonical(details.get('Brand'))
        store_brand = canonical(r.get('store'))
        conflict = bool(detail_brand and store_brand and detail_brand.casefold() != store_brand.casefold())
        brand = detail_brand or store_brand
        form, connection, group = segment(title, path)
        # Retain conflicting evidence for audit instead of silently fixing it.
        rows.append({'parent_asin': r.get('parent_asin'), 'product_title': title,
                     'brand': brand or 'Unknown', 'brand_source': 'details.Brand' if detail_brand else 'store' if store_brand else 'missing',
                     'brand_conflict': conflict, 'details_brand': detail_brand, 'store_brand': store_brand,
                     'form_factor': form, 'connection': connection, 'segment': group,
                     'category_path': path})
    frame = pd.DataFrame(rows)
    if frame.parent_asin.duplicated().any():
        raise ValueError('Duplicate product-family keys in metadata')
    frame.to_parquet(OUT / 'headphone_metadata.parquet', index=False)
    summary = {'metadata_scanned': scanned, 'headphone_product_families': len(frame),
               'unknown_brand_products': int(frame.brand.eq('Unknown').sum()),
               'conflicting_brand_products': int(frame.brand_conflict.sum()),
               'segments': frame.segment.value_counts().to_dict(),
               'brand_aliases': ALIASES, 'elapsed_seconds': round(time.monotonic()-started, 2)}
    (OUT / 'metadata_summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)

if __name__ == '__main__':
    main()
