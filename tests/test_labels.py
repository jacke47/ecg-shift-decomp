from pathlib import Path

import numpy as np
import pytest

from ecgshift.labels import ScoredClasses

EVAL_DIR = Path(__file__).resolve().parents[1] / "third_party" / "evaluation-2021"


@pytest.fixture(scope="module")
def sc():
    return ScoredClasses.from_eval_dir(EVAL_DIR)


def test_26_groups_and_square_weights(sc):
    assert sc.n == 26
    assert sc.weights.shape == (26, 26)
    assert np.allclose(np.diag(sc.weights), 1.0)


def test_equivalent_codes_share_a_group(sc):
    rbbb = sc.encode(["59118001"])          # RBBB
    crbbb = sc.encode(["713427006"])        # complete RBBB
    assert rbbb.sum() == 1 and np.array_equal(rbbb, crbbb)


def test_unscored_codes_encode_to_zero(sc):
    assert sc.encode(["164884008"]).sum() == 0   # ventricular ectopics, unscored


def test_cpsc_annotates_only_its_original_classes(sc):
    names = {a for a, m in zip(sc.abbrevs, sc.annotated("cpsc_2018")) if m}
    assert names == {"AF", "IAVB", "CLBBB|LBBB", "NSR", "PAC|SVPB", "CRBBB|RBBB"}


def test_known_gaps(sc):
    idx = {a: i for i, a in enumerate(sc.abbrevs)}
    assert not sc.annotated("ningbo")[idx["AF"]]           # AF folded into AFL in Ningbo
    assert not sc.annotated("ptb-xl")[idx["PVC|VPB"]]      # PVC mapped to unscored code
    assert sc.annotated("cpsc_2018_extra")[idx["SB"]]      # Extra has SB, CPSC 2018 does not
    assert not sc.annotated("cpsc_2018")[idx["SB"]]


def test_shared_is_intersection(sc):
    shared = sc.shared(["cpsc_2018"], ["ningbo"])
    assert shared.sum() <= sc.annotated("cpsc_2018").sum()
    assert not shared[sc.abbrevs.index("AF")]


def test_nsr_rhythm_mask_only_for_findings_without_rhythm():
    import pandas as pd
    from ecgshift.pipeline.factors import labels_for
    sc = ScoredClasses.from_eval_dir(Path(__file__).resolve().parents[1] / "third_party" / "evaluation-2021")
    # RBBB only (mask), RBBB + NSR (keep), NSR only (keep), nothing (keep), RBBB only in ningbo (keep)
    df = pd.DataFrame({"subsource": ["georgia", "georgia", "cpsc_2018", "cpsc_2018_extra", "ningbo"],
                       "source": ["georgia", "georgia", "cpsc", "cpsc", "ningbo"],
                       "dx": ["59118001", "59118001,426783006", "426783006", "", "59118001"]})
    _, _, m_on = labels_for(df, sc, True, fixes=(), mask_fixes=("nsr_rhythm",))
    _, _, m_no = labels_for(df, sc, True, fixes=(), mask_fixes=())
    nsr = m_on[:, sc.sinus_rhythm]
    assert list(nsr) == [False, True, True, True, bool(m_no[4, sc.sinus_rhythm])]
    assert m_no[0, sc.sinus_rhythm]
    assert (m_on[:, [i for i in range(sc.n) if i != sc.sinus_rhythm]] ==
            m_no[:, [i for i in range(sc.n) if i != sc.sinus_rhythm]]).all()


def test_nsr_rhythm_mask_counts_unscored_codes():
    import pandas as pd
    from ecgshift.pipeline.factors import labels_for
    sc = ScoredClasses.from_eval_dir(Path(__file__).resolve().parents[1] / "third_party" / "evaluation-2021")
    # ST depression only (unscored finding: mask), SVT only (unscored rhythm: keep),
    # ST depression + SVT (keep), ventricular ectopics in cpsc_2018 (mask), ST depression in ptb-xl (keep)
    df = pd.DataFrame({"subsource": ["georgia", "georgia", "cpsc_2018_extra", "cpsc_2018", "ptb-xl"],
                       "source": ["georgia", "georgia", "cpsc", "cpsc", "ptbxl"],
                       "dx": ["429622005", "426761007", "429622005,426761007", "164884008", "429622005"]})
    _, _, m = labels_for(df, sc, True, fixes=(), mask_fixes=("nsr_rhythm",), annotation=False)
    assert list(m[:, sc.sinus_rhythm]) == [False, True, True, False, True]


def test_label_parts_endpoints_match_factor_levels():
    import pandas as pd
    from ecgshift.pipeline import LABEL_PARTS, labels_for, labels_for_parts
    sc = ScoredClasses.from_eval_dir(Path(__file__).resolve().parents[1] / "third_party" / "evaluation-2021")
    df = pd.DataFrame({"subsource": ["georgia", "cpsc_2018", "ningbo", "chapman_shaoxing"],
                       "source": ["georgia", "cpsc", "ningbo", "chapman"],
                       "dx": ["59118001", "426783006", "164889003", ""],
                       "ptbxl_scp_codes": [None] * 4,
                       "ptbxl_validated_by_human": pd.array([pd.NA] * 4, dtype="boolean"),
                       "ptbxl_in_meta": pd.array([pd.NA] * 4, dtype="boolean")})
    for parts, on in ((LABEL_PARTS, True), ((), False)):
        _, y1, m1 = labels_for_parts(df, sc, parts)
        _, y2, m2 = labels_for(df, sc, on)
        assert (y1 == y2).all() and (m1 == m2).all()
    _, _, m = labels_for_parts(df, sc, ("nsr_rhythm",))       # NSR mask without annotation masks
    assert not m[0, sc.sinus_rhythm] and m[:, [i for i in range(sc.n) if i != sc.sinus_rhythm]].all()
    with pytest.raises(ValueError):
        labels_for_parts(df, sc, ("typo",))


def test_pvc_fix_survives_annotation_mask():
    import pandas as pd
    from ecgshift.labels.ptbxl import PVC_SCORED
    from ecgshift.pipeline.factors import annotation_mask
    sc = ScoredClasses.from_eval_dir(Path(__file__).resolve().parents[1] / "third_party" / "evaluation-2021")
    j = int(np.flatnonzero(sc.encode([PVC_SCORED]))[0])
    subs = pd.Series(["ptb-xl", "georgia", "cpsc_2018"])
    assert not annotation_mask(sc, subs)[0, j]                       # as distributed: PTB-XL never labels PVC
    assert not annotation_mask(sc, subs)[2, j]                       # nor does CPSC 2018
    m = annotation_mask(sc, subs, fixes=("pvc",))
    assert m[0, j] and m[1, j] and m[2, j]
    assert (np.delete(m, j, 1) == np.delete(annotation_mask(sc, subs), j, 1)).all()


def test_pvc_fix_remaps_cpsc2018_ventricular_ectopics():
    import pandas as pd
    from ecgshift.labels.ptbxl import PVC_SCORED, VENTRICULAR_ECTOPICS, apply_fixes
    df = pd.DataFrame({"subsource": ["cpsc_2018", "cpsc_2018", "georgia"],
                       "source": ["cpsc", "cpsc", "georgia"],
                       "dx": [VENTRICULAR_ECTOPICS, "164889003", VENTRICULAR_ECTOPICS],
                       "ptbxl_scp_codes": [None, None, None], "ptbxl_validated_by_human": [None] * 3,
                       "ptbxl_in_meta": [None] * 3})
    out = apply_fixes(df, ("pvc",))
    assert PVC_SCORED in out.dx.iloc[0].split(",")        # CPSC 2018 PVC restored
    assert out.dx.iloc[1] == "164889003"                  # other CPSC 2018 records unchanged
    assert out.dx.iloc[2] == VENTRICULAR_ECTOPICS         # other sources unchanged
    assert apply_fixes(df, ("nsr",)).dx.iloc[0] == VENTRICULAR_ECTOPICS
