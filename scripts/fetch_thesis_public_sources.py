"""Fetch pinned public diagnostic rows through read-only Hugging Face APIs."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import urllib.parse
import urllib.request

SOURCES = {"xrag": "AmazonScience/XRAG", "ambigqa": "sewon/ambig_qa"}


def validate_revision(value):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{40}", value):
        raise ValueError("A full lowercase 40-character source revision is required")
    return True


def parse_rows_response(payload):
    if not isinstance(payload, dict) or not isinstance(payload.get("rows"), list):
        raise ValueError("Rows API response is missing a rows list")
    records = []
    for entry in payload["rows"]:
        if not isinstance(entry, dict) or not isinstance(entry.get("row"), dict):
            raise ValueError("Every rows API entry must contain a row object")
        records.append(entry["row"])
    return records


def read_jsonl_prefix(stream, limit):
    records = []
    for line in stream:
        if line.strip():
            records.append(json.loads(line.decode("utf-8")))
            if len(records) == limit:
                break
    if len(records) != limit:
        raise ValueError(f"Raw JSONL ended after {len(records)} rows; expected {limit}")
    return records


def read_jsonl_matches(stream, limit, predicate):
    records = []
    scanned = 0
    for line in stream:
        if not line.strip():
            continue
        scanned += 1
        row = json.loads(line.decode("utf-8"))
        if predicate(row):
            records.append(row)
            if len(records) == limit:
                break
    if len(records) != limit:
        raise ValueError(f"Raw JSONL yielded {len(records)} matching rows after {scanned} scanned; expected {limit}")
    return records, scanned


def deduplicate_source_records(records):
    selected = {}
    duplicates = 0
    for row in records:
        identity = str(row.get("id"))
        if identity in selected:
            duplicates += 1
            if selected[identity].get("a_type") != "corrected" and row.get("a_type") == "corrected":
                selected[identity] = row
        else:
            selected[identity] = row
    return list(selected.values()), duplicates


def _open(url):
    request = urllib.request.Request(url, headers={"User-Agent": "laya-thesis-public-diagnostics/1.0"})
    return urllib.request.urlopen(request, timeout=60)


def _get_bytes(url):
    with _open(url) as response:
        return response.read()


def _get_json(url):
    return json.loads(_get_bytes(url).decode("utf-8"))


def _write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def fetch_source(name, dataset, output, limit):
    revision_url = f"https://huggingface.co/api/datasets/{dataset}/revision/main"
    revision_payload = _get_json(revision_url)
    revision = revision_payload.get("sha") or revision_payload.get("id")
    validate_revision(revision)
    splits_url = f"https://datasets-server.huggingface.co/splits?{urllib.parse.urlencode({'dataset': dataset})}"
    splits = _get_json(splits_url).get("splits")
    if not isinstance(splits, list) or not splits:
        raise ValueError(f"No public splits returned for {dataset}")
    selected = sorted(splits, key=lambda row: (row["config"], row["split"]))[0]
    query = urllib.parse.urlencode({
        "dataset": dataset, "config": selected["config"], "split": selected["split"],
        "offset": 0, "length": limit,
    })
    try:
        records = parse_rows_response(_get_json(f"https://datasets-server.huggingface.co/rows?{query}"))
        acquisition = {"method": "datasets_server_rows", "url": f"https://datasets-server.huggingface.co/rows?{query}"}
    except urllib.error.HTTPError as exc:
        if name != "xrag" or exc.code != 501:
            raise
        raw_url = f"https://huggingface.co/datasets/{dataset}/resolve/{revision}/xrag.{selected['split']}.jsonl"
        with _open(raw_url) as stream:
            records, scanned = read_jsonl_matches(
                stream, limit, lambda row: row.get("language") == "zh" and row.get("crossdoc_type") == 0)
        acquisition = {"method": "raw_jsonl_stream_filtered", "url": raw_url,
                       "filter": {"language": "zh", "crossdoc_type": 0}, "scanned_rows": scanned,
                       "fallback_reason": "datasets-server timestamp parsing returned HTTP 501"}
    records, duplicate_source_ids = deduplicate_source_records(records)
    ids = [str(row.get("id")) for row in records]
    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate public source id in {dataset}")
    rows_path = output / f"{name}.jsonl"
    with rows_path.open("w", encoding="utf-8") as stream:
        for row in records:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    readme_url = f"https://huggingface.co/datasets/{dataset}/raw/main/README.md"
    try:
        readme = _get_bytes(readme_url)
        readme_status = "fetched"
    except Exception as exc:
        readme = f"README fetch failed: {type(exc).__name__}".encode()
        readme_status = type(exc).__name__
    (output / f"{name}-README.md").write_bytes(readme)
    metadata = {
        "dataset": dataset,
        "revision": revision,
        "revision_url": revision_url,
        "config": selected["config"],
        "split": selected["split"],
        "requested_rows": limit,
        "returned_rows": len(records),
        "duplicate_source_ids_prefer_corrected": duplicate_source_ids,
        "acquisition": acquisition,
        "readme_status": readme_status,
        "rows_sha256": hashlib.sha256(rows_path.read_bytes()).hexdigest(),
        "readme_sha256": hashlib.sha256(readme).hexdigest(),
    }
    _write_json(output / f"{name}-revision.json", metadata)
    return metadata


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--limit", type=int, default=100)
    args = parser.parse_args(argv)
    if not 1 <= args.limit <= 100:
        parser.error("limit must be between 1 and 100")
    output = args.output.resolve()
    if output.exists():
        parser.error("Expected a new output directory")
    output.mkdir(parents=True)
    sources = {name: fetch_source(name, dataset, output, args.limit) for name, dataset in SOURCES.items()}
    _write_json(output / "manifest.json", {"scope": "public diagnostic proxy; not enterprise acceptance",
                                           "sources": sources})
    print(json.dumps({"output": str(output), "rows": {name: row["returned_rows"] for name, row in sources.items()}}))


if __name__ == "__main__":
    main()
