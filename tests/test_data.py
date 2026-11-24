from pathlib import Path

import numpy as np
import pytest

from ecgshift.data import LEADS, parse_header, read_signal
from ecgshift.data import code15
from ecgshift.data.cache import bandpass, prepare, resample
from ecgshift.labels import ScoredClasses

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
CPSC_A0001 = RAW / "challenge2021" / "cpsc_2018" / "g1" / "A0001.hea"
needs_cpsc = pytest.mark.skipif(not CPSC_A0001.with_suffix(".mat").exists(), reason="data not downloaded")


@needs_cpsc
def test_parse_header_cpsc():
    h = parse_header(CPSC_A0001)
    assert (h.record, h.fs, h.n_samples) == ("A0001", 500.0, 7500)
    assert h.leads == LEADS and np.all(h.gains == 1000.0)
    assert (h.age, h.sex, h.dx) == (74.0, "M", ("59118001",))


@needs_cpsc
def test_read_signal_units_and_shape():
    sig, n_sat = read_signal(CPSC_A0001)
    assert sig.shape == (7500, 12) and sig.dtype == np.float32
    assert n_sat == 0
    assert 0.2 < np.ptp(sig[:, 1]) < 10          # lead II peak-to-peak in mV


def test_parse_header_unknown_age(tmp_path):
    p = tmp_path / "X1.hea"
    lines = ["X1 12 500 5000"] + [f"X1.mat 16x1+24 1000.0(0)/mV 16 0 0 0 0 {l}" for l in LEADS]
    p.write_text("\n".join(lines + ["# Age: NaN", "# Sex: Unknown", "# Dx: 426783006"]) + "\n")
    h = parse_header(p)
    assert np.isnan(h.age) and h.sex == "U" and h.dx == ("426783006",)


def test_code15_trim_padding():
    x = np.zeros((4096, 12), np.float32)
    x[581:3515] = 1.0
    assert code15.trim_padding(x).shape == (2934, 12)
    assert code15.trim_padding(np.zeros((4096, 12))).shape[0] == 0


def test_code15_labels_land_in_six_groups():
    sc = ScoredClasses.from_eval_dir(ROOT / "third_party" / "evaluation-2021")
    y = sc.encode(code15.LABEL_TO_SNOMED.values())
    names = {a for a, m in zip(sc.abbrevs, y) if m}
    assert names == {"IAVB", "CRBBB|RBBB", "CLBBB|LBBB", "SB", "STach", "AF"}


def test_resample_400_to_500():
    t = np.arange(4000) / 400.0
    sig = np.tile(np.sin(2 * np.pi * 5 * t)[:, None], (1, 12)).astype(np.float32)
    out = resample(sig, 400.0, 500.0)
    assert out.shape == (5000, 12)
    t5 = np.arange(5000) / 500.0
    assert np.abs(out[200:-200, 0] - np.sin(2 * np.pi * 5 * t5[200:-200])).max() < 0.02


def test_bandpass_removes_drift_keeps_qrs_band():
    fs = 500.0
    t = np.arange(5000) / fs
    drift = np.sin(2 * np.pi * 0.2 * t)
    qrs = np.sin(2 * np.pi * 10 * t)
    out = bandpass(np.tile((drift + qrs)[:, None], (1, 12)), fs, 1.0, 45.0, 2)
    mid = slice(500, -500)
    assert np.abs(out[mid, 0] - qrs[mid]).max() < 0.1


def test_prepare_pads_and_crops():
    short = np.ones((3000, 12), np.float32)
    raw, flt, n = prepare(short, 500.0, 500.0, 5000, (1.0, 45.0), 2)
    assert raw.shape == (12, 5000) and n == 3000 and raw[:, 3000:].max() == 0
    long = np.ones((30000, 12), np.float32)
    _, _, n = prepare(long, 500.0, 500.0, 5000, (1.0, 45.0), 2)
    assert n == 5000


def test_signal_file_comes_from_header(tmp_path):
    # mirrors ningbo/g13/S23074.hea, which describes JS23074.mat
    p = tmp_path / "S1.hea"
    lines = ["S1 12 500 5000"] + [f"JS1.mat 16x1+24 1000.0(0)/mV 16 0 0 0 0 {l}" for l in LEADS]
    p.write_text("\n".join(lines) + "\n")
    h = parse_header(p)
    assert h.signal_file == "JS1.mat" and h.record == "JS1"


def test_clean_age_codes():
    import pandas as pd
    from ecgshift.data.index import clean_age
    out = clean_age(pd.Series([300.0, -1.0, 45.0, np.nan]))
    assert out[0] == 90 and np.isnan(out[1]) and out[2] == 45 and np.isnan(out[3])
