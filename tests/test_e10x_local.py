from pathlib import Path

import pytest

from pde_control.records import file_hash, read_json, write_json


def test_local_e10x_redesign_seals_abstention_and_rejects_changed_readout(tmp_path, monkeypatch):
    from reproduce import e10x

    identity = {"unit_id": "e10/production/A/P1/deeponet/LOG2/00/natural", "tier": "LOG2"}
    case = {"identity": identity, "designs": {}}
    pins = {"unit": {"sha256": "a" * 64}}
    readout = tmp_path / "readout.json"
    write_json(readout, {"scope": e10x.LOCAL_SCOPE, "schema": e10x.MEASURE_SCHEMA,
                        "information": "free", "inputs": pins, **identity,
                        "eligibility": {"eligible": False, "reason": "original_d0_unavailable"}})
    digest = file_hash(readout)

    def do_not_optimize(*_args, **_kwargs):
        pytest.fail("Abstained design ran its numerical optimizer")

    monkeypatch.setattr(e10x, "controller_design", do_not_optimize)
    model = train = Path("not-read-when-abstained")
    e10x.redesign(case, model, train, pins, None, None, digest, "DPC", tmp_path, "cpu")
    gain = read_json(tmp_path / "DPC" / "gain.json")
    result = read_json(tmp_path / "DPC" / "redesign.json")
    assert gain["design"] == {"status": "e10x_abstained", "gain": None, "abstention": "original_d0_unavailable"}
    assert result["gain_sha256"] == file_hash(tmp_path / "DPC" / "gain.json")
    assert result["rho_release"] is False
    e10x.redesign(case, model, train, pins, None, None, digest, "DPC", tmp_path, "cpu")
    write_json(readout, {"scope": "changed"})
    with pytest.raises(ValueError, match="checksum"):
        e10x.redesign(case, model, train, pins, None, None, digest, "DPC", tmp_path, "cpu")
