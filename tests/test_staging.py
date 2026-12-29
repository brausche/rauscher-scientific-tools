"""Tests of stage_files."""

import pytest

from rstools import stage_files


@pytest.fixture
def src(tmp_path):
    d = tmp_path / "src"
    d.mkdir()
    for name in ["b.fits", "a.fits", "c.asdf", "notes.txt"]:
        (d / name).write_bytes(name.encode() * 100)
    return d


def test_stages_fits_and_asdf_in_name_order(src, tmp_path):
    dst = tmp_path / "dst"
    staged = stage_files(src, dst=dst)
    assert [f.name for f in staged] == ["a.fits", "b.fits", "c.asdf"]
    for f in staged:
        assert f.read_bytes() == (src / f.name).read_bytes()
    assert not list(dst.glob("*.part"))


def test_nfiles_and_patterns(src, tmp_path):
    assert [f.name for f in stage_files(src, 2, dst=tmp_path / "d1")] == ["a.fits", "b.fits"]
    assert [f.name for f in stage_files(src, dst=tmp_path / "d2", patterns="*.asdf")] == ["c.asdf"]
    # A file matched by two patterns is staged once.
    assert len(stage_files(src, dst=tmp_path / "d3", patterns=("*.fits", "a.*"))) == 2


def test_skips_present_and_recopies_partial(src, tmp_path, capsys):
    dst = tmp_path / "dst"
    stage_files(src, dst=dst)
    (dst / "b.fits").write_bytes(b"truncated")        # e.g. an interrupted copy
    capsys.readouterr()
    stage_files(src, dst=dst)
    out = capsys.readouterr().out
    assert "present a.fits" in out and "copied  b.fits" in out and "present c.asdf" in out
    assert (dst / "b.fits").read_bytes() == (src / "b.fits").read_bytes()


def test_missing_source(tmp_path):
    with pytest.raises(FileNotFoundError):
        stage_files(tmp_path / "nowhere", dst=tmp_path / "dst")
