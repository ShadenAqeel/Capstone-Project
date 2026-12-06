"""export_outputs: one record per extracted claim, counts by label, and the final test folder kept behind the tag.
No model is called: extract and verify are replaced by stubs. The final test folder is never read here."""
import subprocess

import pytest

from nlp import data
from nlp.scripts import export_outputs as E


def test_one_record_per_claim_with_counts(tmp_path):
    (tmp_path / "a.txt").write_text("أ. ب.", encoding="utf-8")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b.txt").write_text("ج.", encoding="utf-8")
    (tmp_path / ".hidden").write_text("x.", encoding="utf-8")

    def extract(text):
        return [{"claim": s, "project": None, "type": "none", "value": None, "date": None} for s in text.split()]

    def verify(claim):
        return {"label": "not_enough_evidence", "evidence": None, "reason": "stub"}

    out = E.export(tmp_path, extract, verify)
    assert out["reports"] == 2 and out["claims"] == 3
    assert [o["report_file"] for o in out["outputs"]] == ["a.txt", "a.txt", "sub/b.txt"]
    assert out["counts_by_label"] == {"consistent": 0, "contradicting": 0, "not_enough_evidence": 3}


def test_the_final_test_folder_is_recognised_without_reading_it():
    assert E.is_test_folder(data.data_dir() / "arabic_reports")
    assert not E.is_test_folder(data.REPO_ROOT / "nlp" / "dev_probe" / "reports")


def test_the_final_test_folder_needs_the_tag(monkeypatch, tmp_path):
    monkeypatch.setattr(E, "repo_state", lambda: {"commit": "x", "dirty": False, "final_tag": None})
    with pytest.raises(SystemExit, match="clean tree on a tag"):
        E.main([str(data.data_dir() / "arabic_reports"), "--out", str(tmp_path / "o.json")])


def test_the_final_test_script_parses():
    script = data.REPO_ROOT / "nlp" / "scripts" / "final_test.sh"
    assert subprocess.run(["bash", "-n", str(script)], capture_output=True).returncode == 0
    text = script.read_text(encoding="utf-8")
    assert "--set test" in text and "m2-final-1" in text and "TEST_RUNS.md" in text


def test_settings_declare_the_final_methods_and_the_team_functions_use_them():
    import inspect

    from nlp import api
    from nlp.evalkit.run import resolve
    from nlp.settings import settings
    final = settings()["final"]
    assert (final["extraction"]["name"], final["verification"]["name"]) == ("llm-v1", "hybrid")
    for method in [final["extraction"], final["verification"], *final["baselines"].values(), *final["comparison"]]:
        assert callable(resolve(method["function"]))
    assert "llm_v1.extract(text)" in inspect.getsource(api.extract_claims)
    assert "hybrid.verify(claim)" in inspect.getsource(api.verify)
    assert set(final["assumptions"]) == {"evidence", "precision"}


def test_a_folder_around_the_test_folder_is_refused(tmp_path):
    assert E.is_test_folder(data.data_dir()) and E.is_test_folder(data.REPO_ROOT)
    with pytest.raises(SystemExit, match="arabic_reports itself"):
        E.main([str(data.data_dir()), "--out", str(tmp_path / "o.json")])
