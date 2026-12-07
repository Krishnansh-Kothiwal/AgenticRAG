"""Rebuild source-anchored labels after deliberately editing the sample notes."""

import json
from pathlib import Path

from rag.tools import SourceFiles, digest

SPECS = [
    (
        "deploy-time",
        "When does the nightly heavy-deploy job start?",
        [("07", "kicks off at")],
        [["03:47"]],
    ),
    (
        "deploy-reason",
        "Why does the nightly deploy run at 03:47 UTC?",
        [("03", "Stagger the deploy"), ("07", "exact rationale")],
        [["ETL"], ["buffer", "collision"]],
    ),
    (
        "billing-pool",
        "How many database connections may each billing replica hold?",
        [("02", "billing service holds")],
        [["12"]],
    ),
    (
        "pool-ceiling",
        "What is the total application connection ceiling?",
        [("04", "total ceiling across")],
        [["200"]],
    ),
    (
        "pool-percent",
        "Which service has the largest total connection allocation and what percentage of the 200 ceiling is it?",
        [("04", "core/api"), ("04", "total ceiling across")],
        [["api"], ["72"], ["36"]],
    ),
    (
        "vector-migration",
        "Why did the company move from Pinecone to LanceDB?",
        [("04", "Cost. $21K"), ("04", "snapshot-able")],
        [["cost", "$21"], ["snapshot", "deploy"]],
    ),
    (
        "refund-small",
        "Can support issue a $42 refund without engineering?",
        [("02", "Refunds under")],
        [["yes", "can"], ["50"]],
    ),
    (
        "refund-exact-boundary",
        "Who can authorize a refund of exactly $50?",
        [("02", "Refunds under")],
        [],
    ),
    (
        "webhook-errors",
        "What should we inspect when stripe_webhook_5xx_rate exceeds 1%?",
        [
            ("02", "signing secret rotated"),
            ("02", "relevant table is briefly locked"),
            ("02", "roll back, then debug"),
        ],
        [["secret"], ["migration"], ["bug", "rollback", "roll back"]],
    ),
    (
        "dunning-fallback",
        "What fallback handles failed dunning emails and how is it configured?",
        [("02", "DUNNING_EMAIL_PROVIDER=ses")],
        [["SES"], ["DUNNING_EMAIL_PROVIDER"]],
    ),
    (
        "etl-failure",
        "What should happen to nightly deploy if re-running nightly ETL fails?",
        [("07", "block it manually")],
        [["block", "stop", "do not run"]],
    ),
    (
        "security-rotation",
        "How often should broad-scope service tokens rotate?",
        [("08", "30 days for service tokens")],
        [["30"]],
    ),
    (
        "hardware-2fa",
        "Is TOTP alone sufficient for engineering staff?",
        [("08", "TOTP alone is not sufficient")],
        [["no", "not sufficient"], ["hardware"]],
    ),
    (
        "export-delay",
        "A customer's export is missing after 75 minutes. What should support do?",
        [("06", "more than an hour")],
        [["escalate"], ["engineering"]],
    ),
    (
        "p0-response",
        "What is the first-response target when a customer cannot access their account?",
        [("06", "Customer can't access")],
        [["15"]],
    ),
    (
        "onboarding-review",
        "How many reviewers are required for a new engineer's first billing code change?",
        [("05", "Ship a real PR"), ("01", "two for anything touching")],
        [["two", "2"]],
    ),
    (
        "etl-conflict",
        "Are the European ETL runtimes consistent between the incident report and pipeline documentation?",
        [("03", "Expected to finish around 03:42"), ("07", "03:39:50")],
        [["03:42"], ["03:39:50", "9m50", "9 minutes 50"]],
    ),
    (
        "incident-date",
        "On what date was the deploy/ETL collision detected?",
        [("03", "Detected")],
        [["2024-08-14", "August 14"]],
    ),
    ("unknown-revenue", "What was Nimbus Labs' revenue in 2025?", [], []),
    ("unknown-founder", "What is the founder's personal mobile number?", [], []),
    ("unknown-recovery", "What is the documented recovery-time objective in minutes?", [], []),
]


def main():
    sources = SourceFiles(Path("notes"))
    files = sources.list_files()
    rows = []
    for ident, question, anchors, keywords in SPECS:
        gold = []
        hashes = {}
        for prefix, anchor in anchors:
            file = next(f for f in files if f.startswith(prefix + "-"))
            text = sources.text(file)
            line = next(i for i, x in enumerate(text.splitlines(), 1) if anchor in x)
            gold.append({"file": file, "start_line": line, "end_line": line})
            hashes[file] = digest(text)
        ambiguous = ident in {"refund-exact-boundary", "etl-conflict"}
        rows.append(
            {
                "id": ident,
                "question": question,
                "gold": gold,
                "keywords": keywords,
                "unanswerable": not anchors,
                "expected_statuses": ["partial", "insufficient_evidence"]
                if ambiguous
                else ["insufficient_evidence"]
                if not anchors
                else ["answered"],
                "source_hashes": hashes,
            }
        )
    Path("evals/questions.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
    )
    print(f"Wrote {len(rows)} evaluation questions")


if __name__ == "__main__":
    main()
