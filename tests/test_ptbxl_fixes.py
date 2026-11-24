import pandas as pd
import pytest

from ecgshift.labels.ptbxl import NSR, PVC_SCORED, apply_fixes, fix_codes

AF, SB, LAFB, VEB = "164889003", "426177001", "445118002", "164884008"


def test_nsr_only_from_sr():
    # NORM without SR on a sinus-bradycardia record: Challenge labels it NSR + SB
    assert fix_codes({NSR, SB}, {"NORM": 100.0, "SBRAD": 0.0}, {"nsr"}) == {SB}
    assert fix_codes({NSR}, {"NORM": 100.0, "SR": 0.0}, {"nsr"}) == {NSR}


def test_pvc_remapped_to_scored_code():
    assert PVC_SCORED in fix_codes({VEB}, {"PVC": 0.0}, {"pvc"})


def test_likelihood_drops_only_uncertain_diagnostic_labels():
    out = fix_codes({LAFB, AF}, {"LAFB": 50.0, "AFIB": 0.0}, {"likelihood"})
    assert out == {AF}                      # rhythm statement (likelihood 0) is kept
    assert fix_codes({LAFB}, {"LAFB": 100.0}, {"likelihood"}) == {LAFB}


def test_likelihood_with_nsr_ignores_norm_support():
    # NSR supported by SR (0 = not graded) survives even if NORM is uncertain
    assert fix_codes({NSR}, {"NORM": 50.0, "SR": 0.0}, {"likelihood", "nsr"}) == {NSR}
    assert fix_codes({NSR}, {"NORM": 50.0, "SR": 0.0}, {"likelihood"}) == {NSR}
    assert fix_codes({NSR}, {"NORM": 50.0}, {"likelihood"}) == set()


def _toy_index():
    return pd.DataFrame({
        "subsource": ["ptb-xl", "ptb-xl", "ptb-xl", "georgia"],
        "dx": [f"{NSR},{SB}", NSR, NSR, NSR],
        "ptbxl_scp_codes": ["{'NORM': 100.0, 'SBRAD': 0.0}", "{'SR': 0.0}", None, None],
        "ptbxl_validated_by_human": pd.array([True, False, pd.NA, pd.NA], dtype="boolean"),
        "ptbxl_in_meta": pd.array([True, True, False, pd.NA], dtype="boolean"),
    })


def test_apply_fixes_filters_and_leaves_other_sources():
    out = apply_fixes(_toy_index(), {"nsr", "validated"})
    assert list(out.index) == [0, 3]        # unvalidated and not-in-meta rows dropped
    assert out.at[0, "dx"] == SB and out.at[3, "dx"] == NSR


def test_no_fixes_is_identity_and_unknown_fix_raises():
    df = _toy_index()
    assert apply_fixes(df, set()) is df
    with pytest.raises(ValueError):
        apply_fixes(df, {"typo"})
