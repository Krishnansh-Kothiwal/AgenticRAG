"""Deterministic citation integrity plus a separate model support assessment."""

from .schemas import Claim, Passage, Verification
from .tools import SourceFiles, calculate, digest


def integrity_errors(
    claim: Claim,
    evidence: dict[str, Passage],
    sources: SourceFiles,
    external_store=None,
) -> list[str]:
    errors = []
    for citation in claim.citations:
        p = evidence.get(citation.evidence_id)
        if p is None:
            errors.append(f"Unknown evidence ID: {citation.evidence_id}")
            continue
        if citation.end_line < citation.start_line:
            errors.append("Reversed citation line range")
            continue
        if p.kind == "source" and p.source_type != "local":
            # Non-local evidence snapshots must match their exact captured content & hash.
            if external_store is not None:
                snapshot = external_store.get(p.id)
                if snapshot is None:
                    errors.append(f"External evidence snapshot missing: {p.id}")
                    continue
                full = snapshot.text
                if digest(full) != p.document_hash:
                    errors.append(f"External evidence hash mismatch: {p.file}")
                if p.text != full:
                    errors.append("External passage differs from captured snapshot")
            else:
                full = p.text
                if digest(full) != p.document_hash:
                    errors.append(f"External evidence hash mismatch: {p.file}")
            lines = full.splitlines(keepends=True)
            if not lines:
                errors.append("External evidence is empty")
                continue
            if not 1 <= citation.start_line <= citation.end_line <= len(lines):
                errors.append("Citation line range is outside the external snapshot")
                continue
            if not p.start_line <= citation.start_line <= citation.end_line <= p.end_line:
                errors.append("Citation line range is outside the supplied passage")
            a = sum(map(len, lines[: citation.start_line - 1]))
            b = sum(map(len, lines[: citation.end_line]))
            if citation.quote not in full[a:b]:
                errors.append("Quote does not match the cited external snapshot lines verbatim")
        elif p.kind == "source":
            try:
                full = sources.text(p.file)
            except (OSError, ValueError, UnicodeError) as exc:
                errors.append(str(exc))
                continue
            if digest(full) != p.document_hash:
                errors.append(f"Source changed: {p.file}")
            if full[p.char_start : p.char_end] != p.text:
                errors.append("Passage differs from source snapshot")
            lines = full.splitlines(keepends=True)
            if not 1 <= citation.start_line <= citation.end_line <= len(lines):
                errors.append("Citation line range is outside the source")
                continue
            if not p.start_line <= citation.start_line <= citation.end_line <= p.end_line:
                errors.append("Citation line range is outside the supplied passage")
            a = sum(map(len, lines[: citation.start_line - 1]))
            b = sum(map(len, lines[: citation.end_line]))
            # Match inside BOTH the exact passage and the declared line range. This rejects
            # quotes copied from another occurrence or from an unseen part of a long line.
            if citation.quote not in full[max(a, p.char_start) : min(b, p.char_end)]:
                errors.append("Quote does not match the cited source lines verbatim")
        else:
            if citation.start_line != 1 or citation.end_line != 1 or citation.quote not in p.text:
                errors.append("Invalid calculation citation")
            if digest(p.text) != p.document_hash or not p.derived_from:
                errors.append("Invalid calculation provenance")
            try:
                expression, answer = p.text.rsplit(" = ", 1)
                if abs(calculate(expression) - float(answer)) > 1e-8:
                    errors.append("Incorrect calculated result")
            except (ValueError, SyntaxError, ZeroDivisionError):
                errors.append("Invalid calculation expression")
            for ident in p.derived_from:
                source = evidence.get(ident)
                if source is None or source.kind != "source":
                    errors.append("Calculation input is not a registered source")
                    continue
                if source.source_type != "local":
                    snap = external_store.get(source.id) if external_store is not None else source
                    if snap is None or digest(snap.text) != source.document_hash:
                        errors.append("External calculation source mismatch")
                else:
                    try:
                        if digest(sources.text(source.file)) != source.document_hash:
                            errors.append("Calculation source changed")
                    except (OSError, ValueError, UnicodeError):
                        errors.append("Calculation source is unavailable")
    return errors


async def verify_claims(
    claims,
    evidence,
    sources,
    brain,
    budget,
    packet,
    external_store=None,
):
    errors = {}
    counts = {}
    for claim in claims:
        counts[claim.id] = counts.get(claim.id, 0) + 1
    for claim in claims:
        issues = integrity_errors(claim, evidence, sources, external_store=external_store)
        if counts[claim.id] != 1:
            issues.append("Claim IDs must be unique")
        if issues:
            errors[claim.id] = issues
    eligible = [c for c in claims if c.id not in errors]
    if eligible:
        report = await brain.complete(
            "verify",
            Verification,
            {"claims": [c.model_dump() for c in eligible], "evidence": packet},
            budget,
        )
        for c in eligible:
            verdicts = [v for v in report.verdicts if v.claim_id == c.id]
            if len(verdicts) != 1 or verdicts[0].status != "supported":
                errors[c.id] = [
                    verdicts[0].reason
                    if len(verdicts) == 1
                    else "Verifier did not return exactly one verdict for this claim"
                ]
    # Check again after the network call so a mid-run source edit cannot pass silently.
    for c in claims:
        issues = integrity_errors(c, evidence, sources, external_store=external_store)
        if issues:
            errors.setdefault(c.id, []).extend(issues)
    return [c for c in claims if c.id not in errors], errors
