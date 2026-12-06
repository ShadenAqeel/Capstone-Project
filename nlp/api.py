"""The two functions the rest of the team calls (project plan, section 7). extract_claims is llm-v1,
verify is the hybrid (decided after the step 4b probe); step 5 declares the final methods.

    extract_claims(text) -> [{claim, project, type, value, date}]
    verify(claim)        -> {label, evidence, reason}

Objects are plain dicts, checked by nlp.schema.check_claim and check_verdict.
"""


def extract_claims(text: str) -> list[dict]:
    """Every checkable statement in a status report (Arabic or English), in document order.

    claim    the sentence exactly as it appears in the text
    project  the project it is about (World Bank project ID), or None when the text does not say
    type     one of nlp.schema.CLAIM_TYPES
    value    a number, an ISO date, or text, as the type requires; None for type "none"
    date     the date the claim refers to (ISO), or None
    """
    from nlp.extract import llm_v1  # step 2: llm-v1 (Claude Haiku); regex-v1 is the baseline
    return llm_v1.extract(text)


def verify(claim: dict) -> dict:
    """Check one claim against the records.

    label     "consistent", "contradicting" or "not_enough_evidence"
    evidence  the record used: {"file", "ref", "value"} or None when nothing in the records applies
    reason    one sentence a PMO reader can follow

    Current method: hybrid (nlp.verify.hybrid): the fine-tuned NLI model chooses the record, the rules compare the
    value. It needs the fine-tuned weights (verification.nli.finetuned_path): when they are missing or were trained
    on other pairs, the first call stops with a message saying how to get them, whatever the claim's type. There is
    no silent fallback to rules-tfidf, which stays in nlp.verify.rules as the baseline.
    """
    from nlp.verify import hybrid, nli
    nli.finetuned_scorer()          # checks the weights once (cached); stops with nli.MissingWeights if they are missing
    return hybrid.verify(claim)
