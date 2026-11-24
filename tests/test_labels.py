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
