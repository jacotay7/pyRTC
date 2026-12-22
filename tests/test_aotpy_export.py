import importlib
import os
import sys
from pathlib import Path

import numpy as np
import pytest

from pyrtc import Telemetry
from pyrtc.exporters import aotpy_export
from pyrtc.scripts import export_aotpy as export_aotpy_cli
import time

import pyshmem

from testsupport import StaticStream, private_stream


pytestmark = pytest.mark.skipif(
    sys.version_info < (3, 11),
    reason=(
        "AOTPy integration tests require Python 3.11+ in CI; "
        "Python 3.10 currently has upstream aotpy incompatibilities."
    ),
)


aotpy = pytest.importorskip("aotpy", reason="aotpy is not installed in this test environment")
RUN_AOTPY_ROUNDTRIP = os.environ.get("PYRTC_RUN_AOTPY_ROUNDTRIP") == "1"


def _make_test_session(monkeypatch, tmp_path, *, include_science=True, slopes_conf=None):
    telemetry_module = importlib.import_module("pyrtc.telemetry")

    streams = {
        "wfs": StaticStream(np.arange(16, dtype=np.int32).reshape(4, 4), 100.0),
        "signal": StaticStream(np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32), 101.0),
        "wfc": StaticStream(np.array([0.1, 0.2], dtype=np.float32), 102.0),
    }
    semantic_tags = {
        "wfs": ["wfs"],
        "signal": ["signal", "slopes"],
        "wfc": ["wfc", "control"],
    }
    stream_names = ["wfs", "signal", "wfc"]

    if include_science:
        streams["psf_short"] = StaticStream(np.ones((8, 8), dtype=np.int32), 103.0)
        streams["psf_long"] = StaticStream(np.full((8, 8), 2.0, dtype=np.float64), 104.0)
        semantic_tags["psf_short"] = ["psf", "science"]
        semantic_tags["psf_long"] = ["psf", "science"]
        stream_names.extend(["psf_short", "psf_long"])

    monkeypatch.setattr(aotpy_export, "_import_aotpy", lambda: aotpy)
    monkeypatch.setattr(telemetry_module, "open_stream", lambda name, **kw: streams[name])

    telemetry = Telemetry({"data_dir": str(tmp_path), "functions": []})
    return telemetry.save(
        stream_names,
        2 if include_science else 1,
        semantic_tags=semantic_tags,
        config={
            "metadata": {"name": "Synthetic Export"},
            "slopes": slopes_conf or {"type": "SHWFS", "signal_type": "slopes"},
            "wfc": {"num_modes": 2},
            "loop": {"gain": 0.35},
        },
        metadata={"operator": "pytest"},
    )


def test_telemetry_session_to_aotpy_maps_synthetic_streams(monkeypatch, tmp_path):
    session_path = _make_test_session(monkeypatch, tmp_path, include_science=True)

    system = aotpy_export.telemetry_session_to_aotpy(session_path)

    assert system.name == "Synthetic Export"
    assert system.ao_mode == "SCAO"
    assert len(system.wavefront_sensors) == 1
    assert len(system.wavefront_correctors) == 1
    assert len(system.loops) == 1
    assert len(system.scoring_cameras) == 2
    assert system.wavefront_sensors[0].measurements.data.shape == (2, 2, 2)
    assert system.loops[0].commands.data.shape == (2, 2)
    # Counted here, because these streams carry no frame ids.
    assert list(system.loops[0].time.frame_numbers) == [0, 1]


def test_processed_streams_are_preferred_whatever_their_order():
    names = ["wfs_raw", "wfs", "signal_2d", "signal", "wfc_2d", "wfc"]
    for order in (names, names[::-1]):
        roles = aotpy_export._classify_streams({"streams": [{"name": name} for name in order]})
        assert (roles["wfs"], roles["signal"], roles["wfc"]) == ("wfs", "signal", "wfc")
        assert roles["unmapped"] == []

    for name in ("wfs_raw", "wfsRaw"):  # pyrtc 1.x used the second
        roles = aotpy_export._classify_streams({"streams": [{"name": name}]})
        assert roles["wfs"] == name


def test_generic_signal_from_an_image_reconstructor_is_not_split_into_slopes(monkeypatch, tmp_path):
    session_path = _make_test_session(
        monkeypatch,
        tmp_path,
        slopes_conf={"class_name": "TorchImageReconstructor", "signal_size": 4},
    )

    system = aotpy_export.telemetry_session_to_aotpy(session_path)

    # Four model outputs, not two x/y slope pairs.
    assert system.wavefront_sensors[0].measurements.data.shape == (2, 1, 4)


def test_ring_buffer_dump_exports_to_aotpy(monkeypatch, tmp_path):
    telemetry_module = importlib.import_module("pyrtc.telemetry")
    streams = {
        "wfs": private_stream("rb_wfs", (4, 4), np.int32),
        "signal": private_stream("rb_sig", (4,), np.float32),
        "wfc": private_stream("rb_wfc", (2,), np.float32),
    }
    monkeypatch.setattr(aotpy_export, "_import_aotpy", lambda: aotpy)
    monkeypatch.setattr(
        telemetry_module,
        "open_stream",
        lambda name, **kw: pyshmem.open(streams[name].name, readonly=True),
    )
    telemetry = Telemetry({"data_dir": str(tmp_path), "functions": []})
    names = ["wfs", "signal", "wfc"]
    try:
        telemetry.start_ring_buffer(names, frames=2)
        for frame_id in range(1, 4):
            for name in names:
                shm = streams[name]
                shm.write(np.full(shm.shape, frame_id, dtype=shm.dtype), frame_id=frame_id)
            deadline = time.monotonic() + 5.0
            while any(s["recorded"] < frame_id for s in telemetry.ring_buffer_status().values()):
                assert time.monotonic() < deadline
                time.sleep(1e-3)
        session_path = telemetry.dump_ring_buffer(
            semantic_tags={
                "wfs": ["wfs"],
                "signal": ["signal", "slopes"],
                "wfc": ["wfc", "control"],
            },
            config={
                "metadata": {"name": "Ring Export"},
                "slopes": {"type": "SHWFS", "signal_type": "slopes"},
                "wfc": {"num_modes": 2},
                "loop": {"gain": 0.35},
            },
        )
    finally:
        telemetry.stop_ring_buffer()

    system = aotpy_export.telemetry_session_to_aotpy(session_path)
    assert system.name == "Ring Export"
    assert system.wavefront_sensors[0].measurements.data.shape == (2, 2, 2)
    assert system.loops[0].commands.data.shape == (2, 2)
    # The recorded frame ids, so frames can be matched across streams.
    assert list(system.loops[0].time.frame_numbers) == [2, 3]


@pytest.mark.skipif(
    not RUN_AOTPY_ROUNDTRIP,
    reason="Set PYRTC_RUN_AOTPY_ROUNDTRIP=1 to run the upstream AOTPy FITS round-trip integration test.",
)
def test_aotpy_export_roundtrip_integration(monkeypatch, tmp_path):
    session_path = _make_test_session(monkeypatch, tmp_path, include_science=True)

    output_path = tmp_path / "exported_session.fits"
    exported = aotpy_export.export_telemetry_session_to_aotpy(session_path, output_path)
    reopened = aotpy.AOSystem.read_from_file(exported)

    assert reopened.name == "Synthetic Export"
    assert len(reopened.wavefront_sensors) == 1
    assert len(reopened.wavefront_correctors) == 1
    assert len(reopened.loops) == 1


def test_aotpy_export_surfaces_missing_optional_dependency(monkeypatch, tmp_path):
    telemetry_module = importlib.import_module("pyrtc.telemetry")

    monkeypatch.setattr(
        telemetry_module,
        "open_stream",
        lambda name, **kw: StaticStream(np.array([1.0, 2.0], dtype=np.float32), 10.0),
    )
    monkeypatch.setattr(
        aotpy_export.importlib,
        "import_module",
        lambda name: (_ for _ in ()).throw(ImportError("missing aotpy")),
    )

    telemetry = Telemetry({"data_dir": str(tmp_path), "functions": []})
    session_path = telemetry.save("signal", 1)

    with pytest.raises(RuntimeError, match="optional 'aotpy' dependency"):
        aotpy_export.telemetry_session_to_aotpy(session_path)


def test_export_aotpy_cli_writes_default_output(monkeypatch, tmp_path, capsys):
    session_path = tmp_path / "session_example"
    session_path.mkdir()
    default_output = session_path.parent / f"{session_path.name}.fits"

    def _fake_export(session, output_path, **kwargs):
        Path(output_path).write_text("fake aotpy file", encoding="utf-8")
        return Path(output_path)

    monkeypatch.setattr(export_aotpy_cli, "export_telemetry_session_to_aotpy", _fake_export)

    code = export_aotpy_cli.main([str(session_path)])
    captured = capsys.readouterr()

    assert code == 0
    assert "AOTPy export written" in captured.out
    assert default_output.exists()
