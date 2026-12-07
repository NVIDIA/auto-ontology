# ABOUTME: Imports proposed WCIO/IAIABC -> Verum mappings into the :3011 clone as attributes on Verum terms.
# ABOUTME: Each mapped source column becomes an uncertified attribute of its target term; NONE rows stay gaps.
# SPDX-License-Identifier: Apache-2.0
"""Usage (from nvidia-verum/, after map_standards.py):

    uv run --project .. --env-file .env python import_mappings.py out/mapping-sonnet/mapping.tsv

Exports :3011's native model, attaches every mapped element (in every record layout it appears in)
to the target Verum term, and re-imports with replace=false. Attribute ids are derived from the
element and column, so re-running creates nothing new. Nothing is certified: every proposal shows
as Pending Approval for a reviewer.
"""

from __future__ import annotations

import csv
import os
import sys
import uuid
from pathlib import Path
from typing import Any

import yaml

_NAMESPACE = uuid.UUID("6f0c6b7e-3c1a-4a55-9b1e-5e2d7c0a9a11")
# Next.js truncates request bodies at 10 MB in front of route handlers, so a larger model upload
# arrives at the backend as a broken multipart body. Those go to the backend container directly.
FRONTEND_BODY_LIMIT = 10 * 1024 * 1024
BACKEND_CONTAINER = "verum-auto-ontology"


def upload_route(size: int) -> str:
    return "frontend" if size < FRONTEND_BODY_LIMIT else "backend"


def _import_via_backend(path: Path) -> tuple[int, str]:
    """POST the model from inside the backend container, the same unauthenticated call the frontend proxy makes."""
    import subprocess

    inside = f"/tmp/{path.name}"
    subprocess.run(["docker", "cp", str(path), f"{BACKEND_CONTAINER}:{inside}"], check=True)
    script = (
        "import sys,urllib.request,uuid;b=uuid.uuid4().hex;f=open(sys.argv[1],'rb').read();"
        "body=(f'--{b}\\r\\nContent-Disposition: form-data; name=\"file\"; filename=\"m.yaml\"\\r\\n"
        "Content-Type: application/x-yaml\\r\\n\\r\\n').encode()+f+f'\\r\\n--{b}--\\r\\n'.encode();"
        "r=urllib.request.Request('http://127.0.0.1:3001/api/model/import?replace=false&embed=true',data=body,"
        "headers={'Content-Type':f'multipart/form-data; boundary={b}'});"
        "import urllib.error\ntry:\n x=urllib.request.urlopen(r,timeout=3000);print(x.status);print(x.read()[:1500].decode())\n"
        "except urllib.error.HTTPError as e:\n print(e.code);print(e.read()[:1500].decode())"
    )
    out = subprocess.run(["docker", "exec", BACKEND_CONTAINER, "python", "-c", script, inside],
                         capture_output=True, text=True, check=True).stdout
    subprocess.run(["docker", "exec", "-u", "root", BACKEND_CONTAINER, "rm", "-f", inside], check=True)
    status, _, text = out.partition("\n")
    return int(status), text


def _columns_by_name(
    doc: dict[str, Any],
) -> tuple[dict[tuple[str, str, str], str], dict[str, str]]:
    """(database, table, column) -> column id, and column id -> table id."""
    columns, owner = {}, {}
    for db in doc["data_layer"]["databases"]:
        for schema in db["schemas"]:
            database = schema.get("database_name") or ""
            for table in schema["tables"]:
                for column in table["columns"]:
                    columns[(database, table["name"], column["name"])] = column["id"]
                    owner[column["id"]] = table["id"]
    return columns, owner


def proposal_description(row: dict[str, str]) -> str:
    """Pending-review text with the predicate, target, confidence and, when the row carries them, tier and status."""
    tags = " ".join(f"{k} {row[k]}" for k in ("tier", "status", "agreement") if row.get(k))
    return (f"Proposed mapping, pending review: {row['predicate_id']} to {row['object_label']} "
            f"(confidence {row['confidence']}{'; ' + tags if tags else ''}). {row['justification']}")


def drop_proposals(doc: dict[str, Any], standard: str) -> int:
    """Remove earlier proposals of one source (attribute names start with '<STANDARD> ') from the exported model."""
    prefix = f"{standard.upper()} "
    n = 0
    for term in doc["semantic_layer"]["terms"]:
        keep = [a for a in term["columns_attributes"] if not a["name"].startswith(prefix)]
        n += len(term["columns_attributes"]) - len(keep)
        term["columns_attributes"] = keep
    return n


def attach_mappings(
    doc: dict[str, Any], rows: list[dict[str, str]], lineage: list[dict[str, str]]
) -> tuple[dict[str, Any], dict[str, int]]:
    columns, owner = _columns_by_name(doc)
    terms = {t["name"]: t for t in doc["semantic_layer"]["terms"]}
    where: dict[tuple[str, str], list[tuple[str, str]]] = {}
    for r in lineage:
        where.setdefault((r["database"], r["source_id"]), []).append(
            (r["table"], r["column"])
        )
    stats = {"mapped_elements": 0, "attributes_added": 0, "gaps": 0, "unresolved": 0}
    for row in rows:
        if row["predicate_id"] == "NONE":
            stats["gaps"] += 1
            continue
        term = terms.get(row["object_label"].split(".")[0])
        if term is None:
            stats["unresolved"] += 1
            continue
        stats["mapped_elements"] += 1
        existing = {a["id"] for a in term["columns_attributes"]}
        for table, column in where.get((row["standard"], row["subject_id"]), []):
            column_id = columns.get((row["standard"], table, column))
            if column_id is None:
                continue
            attr_id = str(
                uuid.uuid5(
                    _NAMESPACE,
                    f"{row['standard']}:{row['subject_id']}:{table}:{column}",
                )
            )
            if attr_id in existing:
                continue
            term["columns_attributes"].append(
                {
                    "id": attr_id,
                    "name": f"{row['standard'].upper()} {row['subject_id']} {row['subject_label']}",
                    "description": proposal_description(row),
                    "column_id": column_id,
                }
            )
            if owner[column_id] not in term["represents"]:
                term["represents"].append(owner[column_id])
            stats["attributes_added"] += 1
    return doc, stats


def main(mapping_tsv: Path, lineage_csv: Path = Path("out/standards/columns.csv")) -> None:
    import requests

    base = "http://localhost:3011"
    session = requests.Session()
    session.headers["Origin"] = base
    session.post(
        f"{base}/api/auth/sign-in/email",
        json={
            "email": os.environ["AUTO_ONTOLOGY_ADMIN_EMAIL"],
            "password": os.environ["AUTO_ONTOLOGY_ADMIN_PASSWORD"],
        },
        timeout=30,
    ).raise_for_status()
    exported = session.post(
        f"{base}/api/model/export",
        json={"databases": [], "format": "auto_ontology"},
        timeout=600,
    )
    exported.raise_for_status()
    doc = yaml.safe_load(exported.text)
    with open(mapping_tsv, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    with open(lineage_csv, encoding="utf-8") as fh:
        lineage = list(csv.DictReader(fh))
    doc, stats = attach_mappings(doc, rows, lineage)
    print(stats)
    out = Path("out/import/verum-with-mappings.yaml")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(doc, sort_keys=False, allow_unicode=True))
    if upload_route(out.stat().st_size) == "backend":
        status, text = _import_via_backend(out)
        print(status, text[:1500])
        if status >= 400:
            raise RuntimeError(f"import failed: {status}")
        return
    with open(out, "rb") as fh:
        result = session.post(
            f"{base}/api/model/import",
            params={"replace": "false", "embed": "true"},
            files={"file": (out.name, fh, "application/x-yaml")},
            timeout=3000,
        )
    print(result.status_code, result.text[:1500])
    result.raise_for_status()


if __name__ == "__main__":
    main(Path(sys.argv[1]), *[Path(a) for a in sys.argv[2:3]])
