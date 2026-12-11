# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import pytest

from auto_ontology.unstructured import code

LANG_CASES: dict[str, tuple[str, str, str]] = {
    "python": (
        'import os\n\n@dataclass\nclass Plan:\n    """Billing plan."""\n\n'
        "    def price(self) -> int:\n        return 3\n\n"
        "    def renew(self) -> None:\n        print('é renewed')\n\n"
        "def helper():\n    return 'x' * 3\n",
        "Plan Plan.price Plan.renew helper",
        "os",
    ),
    "go": (
        "package main\n\ntype Plan struct{ id int }\ntype Addon struct{}\n"
        "type Box[T any] struct{}\n\n"
        "func (p *Plan) Price() int {\n\treturn 3\n}\n"
        "func (a Addon) Price() int {\n\treturn 2\n}\n"
        "func (b *Box[T]) Get() T { var z T; return z }\nfunc main() {}\n",
        "Plan Addon Box Plan.Price Addon.Price Box.Get main",
        "Price Get",
    ),
    "typescript": (
        "export class Plan {\n  price(): number { return 3 }\n"
        "  renew(): void { console.log('renewed') }\n}\n"
        "export function helper(n: number) { return n }\n",
        "Plan Plan.price Plan.renew helper",
        "console",
    ),
    "java": (
        "public class Plan {\n  public int price() { return 3; }\n"
        "  private void renew() {}\n}\n",
        "Plan Plan.price Plan.renew",
        "",
    ),
    "rust": (
        "pub mod billing {\n    pub type PlanId = u32;\n"
        "    pub struct Plan { id: PlanId }\n"
        "    impl Plan { pub fn price(&self) -> u32 { 3 } }\n"
        "    pub fn make() -> Plan { Plan { id: 1 } }\n}\n",
        "billing billing.PlanId billing.Plan billing.Plan.price billing.make",
        "billing.make.Plan make.Plan",
    ),
    "c": (
        "struct Real { int x; };\n"
        "static int price(struct Foo *a, enum Bar b, union Baz c) {\n"
        "    struct Local *p = 0; return 3;\n}\n"
        "int (*get_cb(int id))(int) { return 0; }\n"
        "int main(void) { return price(0, 0, 0); }\n",
        "Real price get_cb main",
        "price.Foo price.Bar price.Baz price.Local",
    ),
    "cpp": (
        "void f(class Forward *a, struct Data *b, enum Mode m) {}\n"
        "class Plan {\npublic:\n    ~Plan() {}\n"
        "    bool operator==(const Plan&) { return true; }\n};\n",
        "f Plan Plan.~Plan Plan.operator==",
        "f.Forward f.Data f.Mode",
    ),
    "ruby": (
        "module Billing\n  class Plan\n    def price\n      3\n    end\n"
        "    def self.build\n      new\n    end\n  end\nend\n",
        "Billing Billing.Plan Billing.Plan.price Billing.Plan.build",
        "",
    ),
    "sql": (
        "CREATE TABLE customers (id INT);\n"
        "CREATE VIEW active_customers AS SELECT * FROM customers;\n"
        "CREATE FUNCTION calc(x INT) RETURNS INT AS $$ SELECT x; $$ LANGUAGE SQL;\n",
        "customers active_customers calc",
        "",
    ),
    "bash": (
        "deploy() {\n  echo deploying\n}\nfunction cleanup {\n  rm -rf tmp\n}\n",
        "deploy cleanup",
        "echo rm",
    ),
    "yaml": (
        "service:\n  name: billing\n  replicas: 3\n"
        "database:\n  host: localhost\n  port: 5432\n",
        "",
        "",
    ),
}


def _regions(text: str, language: str, budget: int) -> list[code.Region]:
    try:
        return code.code_regions(text, language, budget)
    except Exception as exc:  # Grammars download on first use.
        if type(exc).__name__ in {"DownloadError", "AcquisitionTimeoutError"}:
            pytest.skip(f"The {language} grammar could not be downloaded: {exc}")
        raise


@pytest.mark.parametrize("language", sorted(LANG_CASES))
@pytest.mark.parametrize("budget", [8, 25, 60, 4000])
def test_regions_partition_the_file_and_name_its_definitions(
    language: str, budget: int
) -> None:
    text, exp, unexp = LANG_CASES[language]
    regions = _regions(text, language, budget)
    assert regions[0].start == 0 and regions[-1].end == len(text)
    assert all(a.end == b.start for a, b in zip(regions, regions[1:], strict=False))
    assert all(r.start < r.end for r in regions)
    assert "".join(text[r.start : r.end] for r in regions) == text
    names = {name for r in regions for name in r.symbols}
    assert set(exp.split()) <= names and not names & set(unexp.split())
    floor = min(code._MIN_REGION_VISIBLE, budget // 8)
    if len("".join(text.split())) >= floor:
        assert all(
            len("".join(text[r.start : r.end].split())) >= floor for r in regions
        )
    if budget == 4000:
        assert len(regions) == 1


def test_split_preserves_method_indent_oversized_leaf_and_tiny_file() -> None:
    text = LANG_CASES["python"][0]
    price = next(r for r in _regions(text, "python", 25) if r.symbol == "Plan.price")
    assert text[price.start : price.end].startswith("    def price")
    leaf = "x = '" + "a" * 500 + "'\ny = 1\n"
    assert "".join(leaf[r.start : r.end] for r in _regions(leaf, "python", 20)) == leaf
    tiny = _regions("x = 1\n", "python", 2000)
    assert len(tiny) == 1 and "x = 1\n"[tiny[0].start : tiny[0].end] == "x = 1\n"
    assert code.language_for("notes.md") is None
    assert code.language_for("notes.txt") is None
    assert code.language_for("src/app.go") == "go"


@pytest.mark.parametrize(
    ("language", "text", "budget", "expected", "absent"),
    [
        (
            "python",
            "MAX = 20\nclass Proxy:\n    scheme = 'http'\n    def f(self):\n        local = 1\n",
            4000,
            "MAX Proxy Proxy.scheme Proxy.f",
            "local Proxy.f.local",
        ),
        (
            "go",
            "package main\nconst Max = 20\ntype C struct{ n int }\nfunc F() { x := 1 }\n",
            4000,
            "Max C C.n F",
            "x F.x",
        ),
        (
            "java",
            "class A { static final int MAX = 20; int f() { int local = 1; return local; } }\n",
            4000,
            "A A.MAX A.f",
            "A.f.local",
        ),
        (
            "python",
            "LIMIT = 3\n\ndef f():\n"
            + "".join(f"    value_{i} = compute({i})\n" for i in range(30))
            + "    return LIMIT\n",
            60,
            "LIMIT f",
            "value_0 value_29 f.value_0 f.value_29",
        ),
    ],
)
def test_constants_and_fields_are_symbols_but_locals_are_not(
    language: str, text: str, budget: int, expected: str, absent: str
) -> None:
    regions = _regions(text, language, budget)
    if budget == 60:
        assert len(regions) > 2
    names = {n for r in regions for n in r.symbols}
    assert set(expected.split()) <= names and not names & set(absent.split())


def test_budget_must_be_positive_and_parser_is_not_shared() -> None:
    for bad in (0, -5):
        with pytest.raises(ValueError, match="budget"):
            code.code_regions("def a():\n    return 1\n", "python", bad)
    assert code._parser("python") is not code._parser("python")


@pytest.mark.parametrize(
    ("language", "text", "budget"),
    [
        ("python", "x = " + "+".join(["a"] * 1000) + "\n", 5000),
        (
            "python",
            "x = (\n" + " +\n".join(f"    var_{i}" for i in range(1500)) + "\n)\n",
            2000,
        ),
        ("javascript", "x" + ".then(handle)" * 600 + ";\n", 200),
    ],
)
def test_deeply_nested_expressions_do_not_hit_recursion_limit(
    language: str, text: str, budget: int
) -> None:
    regions = _regions(text, language, budget)
    assert "".join(text[r.start : r.end] for r in regions) == text
    floor = min(code._MIN_REGION_VISIBLE, budget // 8)
    assert all(len("".join(text[r.start : r.end].split())) >= floor for r in regions)


@pytest.mark.parametrize(
    ("language", "head", "method", "tail", "count"),
    [
        (
            "python",
            "@dataclass\nclass BigSubscription:\n",
            "    def method_{i}(self, a: int) -> int:\n        return a * {n}\n\n",
            "",
            45,
        ),
        (
            "typescript",
            "export class BigSubscription {\n",
            "  method_{i}(a: number): number {{ return a * {n}; }}\n",
            "}\n",
            45,
        ),
        (
            "cpp",
            "template <typename T>\nclass BigSubscription {\npublic:\n",
            "    T method_{i}(T a) {{ return a * {n}; }}\n",
            "};\n",
            60,
        ),
    ],
)
def test_large_classes_keep_headers_attached(
    language: str, head: str, method: str, tail: str, count: int
) -> None:
    text = head + "".join(method.format(i=i, n=i + 1) for i in range(count)) + tail
    regions = _regions(text, language, 2000)
    assert "".join(text[r.start : r.end] for r in regions) == text
    assert all(
        len("".join(text[r.start : r.end].split())) >= code._MIN_REGION_VISIBLE
        for r in regions
    )
    assert "method_0" in text[regions[0].start : regions[0].end]
    assert regions[0].symbol == "BigSubscription"
