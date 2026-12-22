"""Run every code cell of the PyWFS notebook, in this process.

The notebook uses the example config with the default stream names. The test
gives every stream a private prefix, so it can run next to other systems.
"""

import json
import os
from pathlib import Path
import uuid

import numpy as np
import pytest

import pyrtc
from pyrtc.component import Component
from testsupport import prefix_system_streams

pytest.importorskip("matplotlib")
try:
    import pyrtc.hardware.oopao_interface  # noqa: F401  (imports OOPAO)
except Exception as exc:  # OOPAO missing or incomplete install
    pytest.skip(f"OOPAO is not importable: {exc}", allow_module_level=True)

NOTEBOOK = Path(__file__).resolve().parents[2] / "examples" / "pywfs" / "pywfs_example_OOPAO.ipynb"


def test_pywfs_notebook_runs(monkeypatch):
    prefix = f"t{os.getpid()}_{uuid.uuid4().hex[:6]}_"
    streams = []
    clear_shms = pyrtc.clear_shms
    read_yaml_file = pyrtc.utils.read_yaml_file

    def _read_with_private_streams(path):
        config = read_yaml_file(path)
        if "loop" in config:
            streams.extend(prefix_system_streams(config, prefix))
            config["loop"]["num_iters_im"] = 1  # two pokes for each of 80 modes
        return config

    monkeypatch.setattr(pyrtc.utils, "read_yaml_file", _read_with_private_streams)
    monkeypatch.setattr(
        pyrtc, "clear_shms", lambda names: clear_shms([prefix + name for name in names])
    )
    monkeypatch.chdir(NOTEBOOK.parent)

    cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    namespace = {}
    try:
        for index, cell in enumerate(cells):
            if cell["cell_type"] != "code":
                continue
            source = "".join(cell["source"]).replace("RUN_SECONDS = 10", "RUN_SECONDS = 1")
            exec(compile(source, f"{NOTEBOOK.name}[{index}]", "exec"), namespace)

        loop = namespace["loop"]
        assert loop.im.shape == (loop.signal_size, loop.num_modes)
        assert np.all(np.linalg.norm(loop.im, axis=0) > 0)
        assert not loop.alive  # the last cell closes the system
        assert streams
    finally:
        for value in list(namespace.values()):
            if isinstance(value, Component):
                value.close()
        clear_shms(streams)
