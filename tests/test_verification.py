import pytest
from conftest import ScriptedBrain, make_claim

from rag.llm import Budget
from rag.tools import SourceFiles
from rag.verification import integrity_errors, verify_claims


def test_valid_citation(settings, passage):
    assert (
        integrity_errors(
            make_claim(passage), {passage.id: passage}, SourceFiles(settings.notes_dir)
        )
        == []
    )


@pytest.mark.parametrize("change", ["quote", "lines", "id"])
def test_fabricated_citation_rejected(settings, passage, change):
    claim = make_claim(passage)
    c = claim.citations[0]
    if change == "quote":
        c.quote = "Deploy starts at 04:00 UTC."
    elif change == "lines":
        c.start_line = c.end_line = 1
    else:
        c.evidence_id = "nonexistent"
    assert integrity_errors(claim, {passage.id: passage}, SourceFiles(settings.notes_dir))


def test_edited_source_invalidates_citations(settings, passage):
    (settings.notes_dir / "a.md").write_text("Changed source")
    assert integrity_errors(
        make_claim(passage), {passage.id: passage}, SourceFiles(settings.notes_dir)
    )


async def test_real_quote_does_not_prove_wrong_claim(settings, passage):
    brain = ScriptedBrain(
        verify=[
            {
                "verdicts": [
                    {
                        "claim_id": "c1",
                        "status": "unsupported",
                        "reason": "Source says 03:47, not 04:00",
                    }
                ]
            }
        ]
    )
    accepted, errors = await verify_claims(
        [make_claim(passage, text="Deploy is at 04:00 UTC.")],
        {passage.id: passage},
        SourceFiles(settings.notes_dir),
        brain,
        Budget(settings),
        [passage.model_dump()],
    )
    assert not accepted and errors


async def test_missing_verdict_fails_closed(settings, passage):
    accepted, errors = await verify_claims(
        [make_claim(passage)],
        {passage.id: passage},
        SourceFiles(settings.notes_dir),
        ScriptedBrain(verify=[{"verdicts": []}]),
        Budget(settings),
        [],
    )
    assert not accepted and errors


async def test_duplicate_claim_ids_fail_closed(settings, passage):
    accepted, errors = await verify_claims(
        [make_claim(passage), make_claim(passage)],
        {passage.id: passage},
        SourceFiles(settings.notes_dir),
        ScriptedBrain(),
        Budget(settings),
        [],
    )
    assert not accepted and errors


async def test_source_edit_during_verification_is_rejected(settings, passage):
    def edit(payload, tools):
        (settings.notes_dir / "a.md").write_text("edited")
        return {"verdicts": [{"claim_id": "c1", "status": "supported", "reason": "fixture"}]}

    accepted, errors = await verify_claims(
        [make_claim(passage)],
        {passage.id: passage},
        SourceFiles(settings.notes_dir),
        ScriptedBrain(verify=[edit]),
        Budget(settings),
        [],
    )
    assert not accepted and errors
