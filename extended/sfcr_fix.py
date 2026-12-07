# ABOUTME: Applies a reviewable ontology patch (rule, attribute and relationship edits, grouped by proposal id) to a
# ABOUTME: copy of the monolith and writes the copy and a log with the old value of every edit. Never data/ontology/.
# SPDX-License-Identifier: Apache-2.0
"""Usage (from nvidia-verum/):

    python3 sfcr_fix.py <patch.yaml> <patched monolith out.json> <log out.json> [--skip-pending]

--skip-pending leaves out the proposals whose decision is pending (the accepted state, used by the RF runs).

The patch names the ontology commit it applies to (ontology.sha). Each proposal has a list of edits:
  rule_set          {rule, fields}               change fields of an existing DQ rule
  rule_add          {rule: {...}}                add a DQ rule (its id must be new)
  attribute_set     {entity, attribute, fields}  change an attribute, in coreAttributes and objectProperties alike
  attribute_add     {entity, attribute: {...}}   add an attribute to coreAttributes (its name must be new)
  relationship_set  {relationship, fields}       change fields of an existing relationship
  entity_add        {domain, entity: {...}}      add an entity to a domain (its id and name must be new)
  entity_set        {entity, fields}             change fields of an existing entity (for example its identityKey)
  relationship_add  {relationship: {...}}        add a relationship (its id must be new; a proposal uses a placeholder
                                                 id such as rel-PROPOSED-ff-01, the incubator allocates the real one)
An edit on a missing target, or an add of a name that exists, stops the patch: nothing is written.
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import yaml

import sfcr_reverse as rv


def _entities(onto: dict) -> dict[str, dict]:
    return {e["name"]: e for d in onto.get("entityDomains", []) for e in d.get("entities", [])}


def _old(target: dict, fields: dict) -> dict:
    return {k: copy.deepcopy(target.get(k)) for k in fields}


def _attribute_copies(onto: dict, entity: dict, name: str) -> list[dict]:
    core = [a for a in entity.get("coreAttributes", []) if isinstance(a, dict) and a.get("name") == name]
    props = [p for p in onto.get("objectProperties", {}).get(entity["id"], {}).get("properties", []) if p.get("name") == name]
    return core + props


def _apply(onto: dict, edit: dict) -> dict | None:
    """One edit on onto (in place). Returns the old values of the changed fields (None for an add)."""
    op = edit.get("op")
    rules = onto["dqRulesCatalog"]["rules"]
    if op == "rule_set":
        rule = next((r for r in rules if r["id"] == edit["rule"]), None)
        if rule is None:
            raise ValueError(f"rule_set: no rule {edit['rule']}")
        old = _old(rule, edit["fields"])
        rule.update(copy.deepcopy(edit["fields"]))
        return old
    if op == "rule_add":
        if any(r["id"] == edit["rule"]["id"] for r in rules):
            raise ValueError(f"rule_add: rule {edit['rule']['id']} exists")
        rules.append(copy.deepcopy(edit["rule"]))
        return None
    if op in {"attribute_set", "attribute_add"}:
        entity = _entities(onto).get(edit["entity"])
        if entity is None:
            raise ValueError(f"{op}: no entity {edit['entity']}")
        if op == "attribute_add":
            if _attribute_copies(onto, entity, edit["attribute"]["name"]):
                raise ValueError(f"attribute_add: {edit['entity']}.{edit['attribute']['name']} exists")
            entity.setdefault("coreAttributes", []).append(copy.deepcopy(edit["attribute"]))
            return None
        copies = _attribute_copies(onto, entity, edit["attribute"])
        if not copies:
            raise ValueError(f"attribute_set: no attribute {edit['entity']}.{edit['attribute']}")
        old = _old(copies[0], edit["fields"])
        for c in copies:
            c.update(copy.deepcopy(edit["fields"]))
        return old
    if op == "relationship_set":
        rel = next((r for r in rv._relationships(onto) if r["id"] == edit["relationship"]), None)
        if rel is None:
            raise ValueError(f"relationship_set: no relationship {edit['relationship']}")
        old = _old(rel, edit["fields"])
        rel.update(copy.deepcopy(edit["fields"]))
        return old
    if op == "entity_set":
        entity = _entities(onto).get(edit["entity"])
        if entity is None:
            raise ValueError(f"entity_set: no entity {edit['entity']}")
        old = _old(entity, edit["fields"])
        entity.update(copy.deepcopy(edit["fields"]))
        return old
    if op == "entity_add":
        domain = next((d for d in onto.get("entityDomains", []) if d.get("id") == edit["domain"]), None)
        if domain is None:
            raise ValueError(f"entity_add: no domain {edit['domain']}")
        new = edit["entity"]
        if any(e["id"] == new["id"] or e["name"] == new["name"] for e in _entities(onto).values()):
            raise ValueError(f"entity_add: {new['name']} ({new['id']}) exists")
        domain.setdefault("entities", []).append(copy.deepcopy(new))
        return None
    if op == "relationship_add":
        new = edit["relationship"]
        if any(r["id"] == new["id"] for r in rv._relationships(onto)):
            raise ValueError(f"relationship_add: {new['id']} exists")
        onto.setdefault("relationships", []).append(copy.deepcopy(new))
        return None
    raise ValueError(f"unknown edit op {op!r}")


def apply_patch(onto: dict, patch: dict, skip_pending: bool = False) -> tuple[dict, list[dict]]:
    """A patched copy of onto and the log of every edit with its proposal id and old values; onto is unchanged.
    With skip_pending, a proposal whose decision is pending waits for a person and is not applied (the accepted state
    of a run); without it, every proposal is applied (the test of a proposed patch)."""
    patched = copy.deepcopy(onto)
    log = []
    for proposal in patch["proposals"]:
        if skip_pending and (proposal.get("decision") or {}).get("choice") == "pending":
            continue
        for edit in proposal["edits"]:
            old = _apply(patched, edit)
            target = edit.get("rule") if isinstance(edit.get("rule"), str) else (edit.get("rule") or {}).get("id")
            if edit["op"] == "entity_add":
                target = edit["entity"]["id"]
            elif edit["op"] == "relationship_add":
                target = edit["relationship"]["id"]
            elif edit["op"] == "entity_set":
                target = edit["entity"]
            target = target or edit.get("relationship") or f"{edit.get('entity')}.{edit['attribute'] if isinstance(edit.get('attribute'), str) else (edit.get('attribute') or {}).get('name')}"
            log.append({"proposal": proposal["id"], "op": edit["op"], "target": target, "old": old,
                        "new": edit.get("fields") or edit.get("rule") or edit.get("entity") or edit.get("relationship")
                        if edit["op"] != "attribute_add" else edit["attribute"]})
    return patched, log


def load_patches(path: Path) -> list[dict]:
    """The patch and, first, every patch it names under `requires` (paths relative to the patch file), in order."""
    patch = yaml.safe_load(Path(path).read_text())
    out: list[dict] = []
    for req in patch.get("requires", []):
        out += load_patches(Path(path).parent / req)
    return out + [patch]


def main(argv: list[str]) -> None:
    skip_pending = "--skip-pending" in argv
    patch_path, out_path, log_path = (Path(a) for a in [a for a in argv if a != "--skip-pending"][:3])
    patches = load_patches(patch_path)
    patch = patches[-1]
    onto = rv.load_ontology(rv.incubator_root(), patch["ontology"]["sha"])
    patched, log = onto, []
    for p in patches:
        patched, part = apply_patch(patched, p, skip_pending)
        log += part
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"ontology": patched}))
    log_path.write_text(json.dumps(log, indent=1, ensure_ascii=False))
    print(f"{len(log)} edits from {sum(len(p['proposals']) for p in patches)} proposals in {len(patches)} patches -> {out_path}")


if __name__ == "__main__":
    main(sys.argv[1:])
