import os
import threading

import numpy as np
import pytest
from astropy.io import fits

import pyrtc.utils as utils


def test_generate_circular_aperture_mask():
    mask = utils.generate_circular_aperture_mask(20, 8, 0.25)
    assert mask.dtype == bool
    assert mask.shape == (20, 20)
    assert np.any(mask)


def test_load_data_npy_and_fits(tmp_path):
    arr = np.arange(9).reshape(3, 3)
    npy_file = tmp_path / "x.npy"
    fits_file = tmp_path / "x.fits"
    np.save(npy_file, arr)
    fits.PrimaryHDU(arr).writeto(fits_file)

    out_npy = utils.load_data(str(npy_file), dtype=np.float32)
    out_fits = utils.load_data(str(fits_file))
    assert out_npy.dtype == np.float32
    assert np.array_equal(out_fits, arr)


def test_tmp_filepath():
    tmp = utils.get_tmp_filepath("/a/b/c.npy", unique_str="u")
    assert tmp.endswith("c_u.npy")


def test_centroid_and_buffer():
    arr = np.zeros((5, 5), dtype=float)
    arr[2, 4] = 3
    c = utils.centroid(arr)
    assert c.shape == (2,)
    buf = np.zeros((3, 2), dtype=float)
    utils.add_to_buffer(buf, np.array([7, 8]))
    assert np.array_equal(buf[-1], np.array([7, 8]))


def test_image_cleanup_and_gaussian_grid():
    img = np.random.RandomState(0).randn(16, 16)
    out = utils.clean_image_for_strehl(img, median_filter_size=1, gaussian_sigma=0)
    assert out.shape == img.shape
    g = utils.gaussian_2d_grid(1, 1, sigma=1.0, grid_size=5)
    assert g.shape == (5, 5)
    assert np.isclose(np.sum(g), 1.0)
    assert np.isclose(g[1, 1], 0.0)


def test_set_affinity_invalid_type():
    assert utils.set_affinity("bad") == -1


@pytest.mark.skipif(not hasattr(os, "sched_setaffinity"), reason="Linux thread affinity")
@pytest.mark.parametrize("request_cores", [0, [0], np.array([0])])
def test_set_affinity_pins_only_the_calling_thread(request_cores):
    before = os.sched_getaffinity(0)
    seen = {}

    def _worker():
        seen["applied"] = utils.set_affinity(request_cores)
        seen["affinity"] = os.sched_getaffinity(0)

    thread = threading.Thread(target=_worker)
    thread.start()
    thread.join()

    assert seen["applied"] == [0]
    assert seen["affinity"] == {0}
    assert os.sched_getaffinity(0) == before


def test_raise_thread_priority_warns_once_without_permission(monkeypatch):
    def _denied(*_args):
        raise PermissionError("not permitted")

    warnings = []

    class _RecordingLogger:
        def warning(self, message, *args):
            warnings.append(message % args)

    monkeypatch.setattr(utils.sys, "platform", "linux")
    monkeypatch.setattr(utils.os, "setpriority", _denied, raising=False)
    monkeypatch.setattr(utils.os, "PRIO_PROCESS", 0, raising=False)
    monkeypatch.setattr(utils, "_PRIORITY_WARNING_EMITTED", False)
    monkeypatch.setattr(utils, "logger", _RecordingLogger())

    assert utils.raise_thread_priority() is None
    assert utils.raise_thread_priority() is None

    assert len(warnings) == 1
    assert "Could not raise thread priority" in warnings[0]
    assert "sudo" not in warnings[0]


def test_set_from_config_and_signal2d():
    conf = {"x": 2}
    assert utils.set_from_config(conf, "x", 1) == 2
    assert utils.set_from_config(conf, "x", 1.0) == 2.0
    layout = np.array([[True, False, True, False], [False, True, False, True]])
    signal = np.arange(np.count_nonzero(layout), dtype=float)
    out = utils.signal_2d(signal, layout)
    assert out.shape == layout.shape


def test_set_from_config_allows_numeric_scalar_coercions_but_not_fractional_ints():
    assert utils.set_from_config({"x": 2.0}, "x", 1) == 2
    assert utils.set_from_config({"x": np.float32(3.0)}, "x", 1) == 3
    assert utils.set_from_config({"x": np.int32(4)}, "x", 1.0) == 4.0

    try:
        utils.set_from_config({"x": 2.5}, "x", 1)
        assert False
    except AssertionError:
        assert True


def test_measure_execution_time():
    calls = {"n": 0}

    def fn(a):
        calls["n"] += a

    med, iqr, c1, c99 = utils.measure_execution_time(fn, (1,), num_iters=3)
    assert med >= 0
    assert iqr >= 0
    assert c1 <= c99


def test_read_yaml_and_bind_socket(tmp_path):
    yaml_file = tmp_path / "c.yaml"
    yaml_file.write_text("a: 1\n")
    conf = utils.read_yaml_file(str(yaml_file))
    assert conf["a"] == 1

    sock = utils.bind_socket("127.0.0.1", 47000, max_attempts=2)
    port = sock.getsockname()[1]
    sock.listen()
    with pytest.raises(RuntimeError, match=str(port)):
        utils.bind_socket("127.0.0.1", port)
    sock.close()


def test_load_data_unsupported(tmp_path):
    bad = tmp_path / "x.txt"
    bad.write_text("x")
    try:
        utils.load_data(str(bad))
        assert False
    except ValueError:
        assert True
