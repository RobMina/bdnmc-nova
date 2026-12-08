"""Stage 1 end to end on a generic card (CPU, a few 2^16-trial blocks): HEPEVT lines in the conventions of the
existing NOvA chain, and the frame applied."""
import json
from pathlib import Path

import numpy as np
import pytest

from bdnmc_nova import generate

HERE = Path(__file__).parent
CARD = HERE / "data" / "generic_mb_pi0_m005.dat"


def test_set_keys():
    text = "a 1\nb 2\n# c 3\n"
    assert generate.set_keys(text, {"b": "5"}) == "a 1\nb 5\n# c 3\n"
    with pytest.raises(KeyError):
        generate.set_keys(text, {"c": "1"})


def test_generate_writes_hepevt(tmp_path):
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps({"frame": {"origin_m": [0.0, 0.0, 490.0], "pitch_rad": 0.0, "yaw_rad": 0.0},
                               "card_overrides": {"seed": "7"}}))
    out, summ = tmp_path / "events.txt", tmp_path / "summary.json"
    s = generate.main([str(CARD), "--out", str(out), "--config", str(cfg), "--trials", str(4 << 16), "--batch", "4",
                       "--summary", str(summ)])
    assert s["events"] > 0 and s["accepted_dm"] >= s["events"] and "seed 7" in s["card_text"]
    lines = out.read_text().splitlines()
    parts = [l.split() for l in lines if len(l.split()) == 15]
    heads = [l.split() for l in lines if len(l.split()) == 2]
    assert len(heads) == s["events"] and len(parts) == 2 * s["accepted_dm"]
    el, dm = parts[0::2], parts[1::2]
    assert all(p[:6] == ["1", "11", "0", "-1", "-1", "-1"] for p in el)
    assert all(p[:6] == ["2", "18", "0", "-1", "-1", "-1"] for p in dm)
    z = np.array([float(p[13]) for p in el])  # cm, relative to the frame origin at z = 490 m (the card's detector)
    assert np.abs(z).max() < 1000.0
    assert json.loads(summ.read_text())["precision"] in ("float32", "float64")


def test_particle_lists():
    text = "production_channel pi0_decay\nparticle_list_file /a/pi0.dat\n# particle_list_file x\n" \
           "production_channel eta_decay\nparticle_list_file eta.dat\n"
    assert generate.particle_lists(text) == ["/a/pi0.dat", "eta.dat"]
    assert generate.particle_lists("model Dark_Photon\n") == []


def list_card(tmp_path, name):
    """The generic card with its pi0 parents from a list `name` (with positions): 4000 forward pi0 near the
    origin, written to tmp_path/list.dat."""
    rng = np.random.default_rng(5)
    n = 4000
    p = np.column_stack([rng.normal(0, 0.15, n), rng.normal(0, 0.15, n), rng.uniform(0.5, 4.0, n)])
    e = np.sqrt((p ** 2).sum(1) + 0.1349768 ** 2)
    pos = np.column_stack([rng.normal(0, 0.01, n), rng.normal(0, 0.01, n), rng.uniform(0, 0.5, n), np.zeros(n)])
    np.savetxt(tmp_path / "list.dat", np.column_stack([p, e, pos]), fmt="%.6e", header="px py pz E x y z t")
    text = CARD.read_text().replace("production_distribution pi0_sanfordwang",
                                    f"production_distribution particle_list\nparticle_list_file {name}\n"
                                    "particle_list_position true")
    card = tmp_path / "list_card.dat"
    card.write_text(text)
    return card


def test_generate_reads_a_particle_list(tmp_path, monkeypatch):
    # a relative list path is read from the working directory, as stock reads it
    monkeypatch.chdir(tmp_path)
    card = list_card(tmp_path, "list.dat")
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps({"frame": {"origin_m": [0.0, 0.0, 490.0], "pitch_rad": 0.0, "yaw_rad": 0.0}}))
    s = generate.main([str(card), "--out", str(tmp_path / "events.txt"), "--config", str(cfg), "--trials",
                       str(4 << 16), "--batch", "4"])
    assert s["events"] > 0
    assert s["particle_lists"] == [{"path": "list.dat", "bytes": (tmp_path / "list.dat").stat().st_size}]


def test_generate_refuses_a_missing_list(tmp_path):
    card = list_card(tmp_path, str(tmp_path / "missing.dat"))
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps({"frame": {"origin_m": [0.0, 0.0, 0.0], "pitch_rad": 0.0, "yaw_rad": 0.0}}))
    with pytest.raises(FileNotFoundError, match="missing.dat"):
        generate.main([str(card), "--out", str(tmp_path / "events.txt"), "--config", str(cfg), "--trials", "65536"])
