import numpy as np
import pytest
import importlib

wfc_mod = importlib.import_module("pyrtc.wavefront_corrector")


def test_modal_to_zonal_with_flat():
    corr = np.array([1.0, 2.0], dtype=np.float32)
    m2c = np.array([[1, 0], [0, 1], [1, 1]], dtype=np.float32)
    flat = np.array([0.5, 0.5, 0.5], dtype=np.float32)
    out = wfc_mod.ModaltoZonalWithFlat(corr, m2c, flat)
    assert out.shape == (3,)


def test_wavefront_corrector_core(monkeypatch, tmp_path):
    from testsupport import private_stream

    monkeypatch.setattr(wfc_mod, "create_stream", private_stream)

    conf = {
        "name": "wfc",
        "num_actuators": 9,
        "num_modes": 4,
        "m2c_file": "",
        "frame_delay": 1,
        "save_file": str(tmp_path / "shape.npy"),
        "functions": [],
    }
    wfc = wfc_mod.WavefrontCorrector(conf)

    layout = np.ones((3, 3), dtype=bool)
    wfc.set_layout(layout)
    assert wfc.correction_vector_2d is not None

    m2c = np.random.RandomState(0).randn(9, 4).astype(np.float32)
    wfc.set_m2c(m2c)
    assert wfc.M2C.shape == (9, 4)

    corr = np.ones(4, dtype=np.float32)
    wfc.write(corr)
    assert np.array_equal(wfc.read(), corr)

    wfc.send_to_hardware()
    assert wfc.current_shape.shape == (9,)

    wfc.push(1, 0.25)
    pushed = wfc.read()
    assert np.isclose(pushed[1], 0.25)

    wfc.flatten()
    assert np.all(wfc.read() == 0)

    wfc.deactivate_actuators([0, 2])
    assert not wfc.actuator_status[0]
    wfc.reactivate_actuators([0, 2])
    assert wfc.actuator_status[0]

    wfc.save_shape()
    assert (tmp_path / "shape.npy").exists()


def test_wavefront_corrector_applies_command_cap(monkeypatch):
    from testsupport import private_stream

    monkeypatch.setattr(wfc_mod, "create_stream", private_stream)

    conf = {
        "name": "wfc",
        "num_actuators": 3,
        "num_modes": 3,
        "m2c_file": "",
        "command_cap": 0.5,
        "functions": [],
    }
    wfc = wfc_mod.WavefrontCorrector(conf)

    wfc.set_m2c(np.eye(3, dtype=np.float32))
    wfc.write(np.array([2.0, -0.75, 0.25], dtype=np.float32))

    wfc.send_to_hardware()

    assert np.allclose(wfc.current_shape, np.array([0.5, -0.5, 0.25], dtype=np.float32))


def test_wavefront_corrector_clears_wfc2d_outside_layout(monkeypatch):
    from testsupport import private_stream

    monkeypatch.setattr(wfc_mod, "create_stream", private_stream)

    conf = {
        "name": "wfc",
        "num_actuators": 5,
        "num_modes": 5,
        "m2c_file": "",
        "functions": [],
    }
    wfc = wfc_mod.WavefrontCorrector(conf)

    layout = np.array(
        [
            [False, True, False],
            [True, True, True],
            [False, True, False],
        ],
        dtype=bool,
    )
    wfc.set_layout(layout)
    wfc.set_m2c(np.eye(5, dtype=np.float32))
    wfc.write(np.arange(5, dtype=np.float32))

    # Simulate stale garbage in the non-actuator area from a previous frame.
    wfc.correction_vector_2d_template[:] = 1234.0

    wfc.send_to_hardware()

    wfc2d = wfc.correction_vector_2d.read()
    assert np.all(wfc2d[~layout] == 0.0)
    assert np.array_equal(wfc2d[layout], np.arange(5, dtype=np.float32))


def test_wavefront_corrector_reports_saturation(monkeypatch, caplog):
    from testsupport import private_stream

    monkeypatch.setattr(wfc_mod, "create_stream", private_stream)
    wfc = wfc_mod.WavefrontCorrector(
        {
            "name": "wfc",
            "num_actuators": 4,
            "num_modes": 4,
            "m2c_file": "",
            "command_cap": 0.5,
            "saturation_warn_fraction": 0.5,
            "functions": [],
        }
    )
    wfc.set_m2c(np.eye(4, dtype=np.float32))
    try:
        wfc.write(np.array([0.1, 0.2, -0.3, 0.4], dtype=np.float32))
        wfc.send_to_hardware()
        status = wfc.safety_status()
        assert status["saturated_actuators"] == 0 and status["alerts"] == []

        wfc.write(np.array([2.0, -0.75, 0.25, 0.1], dtype=np.float32))
        wfc.send_to_hardware()
        status = wfc.safety_status()
        assert status["saturated_actuators"] == 2
        assert status["saturated_fraction"] == pytest.approx(0.5)
        assert status["saturated_frames"] == 1
        assert status["alerts"] == ["2/4 actuators at command_cap=0.5"]
        assert "2 of 4 actuators (50%) at command_cap=0.5" in caplog.text
    finally:
        wfc.close()


def test_wavefront_corrector_without_cap_reports_no_saturation(monkeypatch):
    from testsupport import private_stream

    monkeypatch.setattr(wfc_mod, "create_stream", private_stream)
    wfc = wfc_mod.WavefrontCorrector(
        {"name": "wfc", "num_actuators": 2, "num_modes": 2, "m2c_file": "", "functions": []}
    )
    try:
        wfc.set_m2c(np.eye(2, dtype=np.float32))
        wfc.write(np.array([5.0, -5.0], dtype=np.float32))
        wfc.send_to_hardware()
        assert wfc.safety_status()["saturated_actuators"] == 0
        assert wfc.safety_status()["alerts"] == []
    finally:
        wfc.close()


def _limited_wfc(monkeypatch, **conf):
    from testsupport import private_stream

    monkeypatch.setattr(wfc_mod, "create_stream", private_stream)
    wfc = wfc_mod.WavefrontCorrector(
        {"name": "wfc", "num_actuators": 4, "num_modes": 4, "m2c_file": "", "functions": [], **conf}
    )
    wfc.set_m2c(np.eye(4, dtype=np.float32))
    return wfc


def _apply(wfc, command):
    wfc.write(np.array(command, dtype=np.float32))
    wfc.send_to_hardware()
    return wfc.current_shape


def test_one_sided_command_limit(monkeypatch):
    """``command_min: 0`` alone: an actuator that only pushes, with no upper limit."""
    wfc = _limited_wfc(monkeypatch, command_min=0)
    try:
        shape = _apply(wfc, [-1.0, 0.0, 0.5, 7.0])
        assert np.allclose(shape, [0.0, 0.0, 0.5, 7.0])
        assert shape.dtype == np.float32
        assert wfc.safety_status()["saturated_actuators"] == 2  # at or below the limit
        assert wfc.command_limits()[1] is None
    finally:
        wfc.close()


@pytest.mark.parametrize("shape", [(4, 3), (5, 4)])
def test_m2c_file_must_match_the_corrector(monkeypatch, tmp_path, shape):
    """It used to fail on the first frame instead of at start-up."""
    path = tmp_path / "m2c.npy"
    np.save(path, np.zeros(shape))
    with pytest.raises(ValueError, match=r"needs \(num_actuators, num_modes\) = \(4, 4\)"):
        _limited_wfc(monkeypatch, m2c_file=str(path))
    np.save(path, np.eye(4))
    wfc = _limited_wfc(monkeypatch, m2c_file=str(path))
    wfc.close()


def test_per_actuator_command_limits(monkeypatch, tmp_path):
    upper = tmp_path / "upper.npy"
    np.save(upper, np.array([1.0, 2.0, 3.0, 4.0]))
    wfc = _limited_wfc(monkeypatch, command_min=[0.0, -1.0, 0.0, -1.0], command_max=str(upper))
    try:
        assert np.allclose(_apply(wfc, [5.0, 5.0, -5.0, -5.0]), [1.0, 2.0, 0.0, -1.0])
        status = wfc.safety_status()
        assert status["saturated_actuators"] == 4
        assert status["alerts"] == ["4/4 actuators at a command limit"]
    finally:
        wfc.close()


def _floating_wfc(monkeypatch, layout, **conf):
    from testsupport import private_stream

    monkeypatch.setattr(wfc_mod, "create_stream", private_stream)
    count = int(np.count_nonzero(layout))
    wfc = wfc_mod.WavefrontCorrector(
        {"name": "wfc", "num_actuators": count, "num_modes": count, "functions": [], **conf}
    )
    wfc.set_layout(np.asarray(layout, dtype=bool))
    return wfc


@pytest.mark.parametrize(
    ("radius", "dead"),
    [(0, [4]), (1e-3, [4]), (1, list(range(9)))],
    ids=["zero-radius", "tiny-radius", "all-dead"],
)
def test_dead_actuator_without_neighbours_is_held_at_the_flat(monkeypatch, radius, dead):
    """These cases used to divide by zero and send NaN to the device."""
    wfc = _floating_wfc(monkeypatch, np.ones((3, 3)))
    wfc.floating_influence_radius = radius
    try:
        wfc.set_flat(np.full(9, 0.25))
        wfc.deactivate_actuators(dead)
        shape = _apply(wfc, np.ones(9))
        expected = np.full(9, 1.25)
        expected[dead] = 0.25
        assert np.allclose(shape, expected)
    finally:
        wfc.close()


def test_reactivated_actuators_follow_their_commands_again(monkeypatch):
    wfc = _floating_wfc(monkeypatch, np.ones((3, 3)))
    try:
        command = np.arange(9, dtype=np.float32) ** 2
        wfc.deactivate_actuators([4, 5])
        assert not np.allclose(_apply(wfc, command), command)
        wfc.reactivate_actuators([5])
        assert _apply(wfc, command)[5] == 25.0
        wfc.reactivate_actuators([4])  # the last dead one
        assert np.array_equal(_apply(wfc, command), command)
    finally:
        wfc.close()


def test_dead_actuators_never_follow_each_other(monkeypatch):
    """Deactivating one at a time gives the same result as all at once."""
    layout = np.ones((3, 4))  # not square: used to raise
    together = _floating_wfc(monkeypatch, layout)
    stepwise = _floating_wfc(monkeypatch, layout)
    try:
        together.deactivate_actuators([4, 5])
        stepwise.deactivate_actuators([4])
        stepwise.deactivate_actuators([5])
        assert np.array_equal(stepwise.float_matrix, together.float_matrix)
        assert np.all(stepwise.float_matrix[np.ix_([4, 5], [4, 5])] == 0)
        assert np.allclose(stepwise.float_matrix.sum(axis=1), 1.0)  # a flat push stays flat
        # Actuator 4 is at (1, 0): its live neighbours at (0, 0) and (2, 0) weigh the same.
        assert stepwise.float_matrix[4, 0] == stepwise.float_matrix[4, 8] > 0
        with pytest.raises(ValueError, match="actuator indices"):
            stepwise.deactivate_actuators([12])
    finally:
        together.close()
        stepwise.close()


def test_command_limits_apply_to_the_flat_and_combine_with_cap(monkeypatch):
    wfc = _limited_wfc(monkeypatch, command_min=0.0, command_max=10.0, command_cap=2.0)
    try:
        wfc.flat = np.full(4, 1.5, dtype=np.float32)
        # flat + command: 0.5 (inside), 3.5 (cap is tighter than command_max), -0.5 (min)
        assert np.allclose(_apply(wfc, [-1.0, 2.0, -2.0, 0.0]), [0.5, 2.0, 0.0, 1.5])
        wfc.command_cap = 5.0  # changed at run time, as through set_property
        assert np.allclose(_apply(wfc, [-1.0, 2.0, -2.0, 0.0]), [0.5, 3.5, 0.0, 1.5])
    finally:
        wfc.close()


def test_corrector_ignores_gpu_device(monkeypatch, caplog):
    """Its kernel is numba, and the loop writes commands from the CPU."""
    monkeypatch.setattr("pyrtc.component.normalize_gpu_device", lambda device, *_: device)
    wfc = _limited_wfc(monkeypatch, gpu_device="cuda:0")
    try:
        assert wfc.gpu_device is None
        assert "ignoring gpu_device=cuda:0" in caplog.text
        assert np.allclose(_apply(wfc, [1.0, 2.0, 3.0, 4.0]), [1.0, 2.0, 3.0, 4.0])
    finally:
        wfc.close()


def test_set_command_limits_at_run_time_and_validation(monkeypatch):
    wfc = _limited_wfc(monkeypatch)
    try:
        assert wfc.command_limits() == (None, None)
        assert np.allclose(_apply(wfc, [-9.0, 9.0, 0.0, 0.0]), [-9.0, 9.0, 0.0, 0.0])
        wfc.set_command_limits(-1.0, [1.0, 2.0, 3.0, 4.0])
        assert np.allclose(_apply(wfc, [-9.0, 9.0, 0.0, 0.0]), [-1.0, 2.0, 0.0, 0.0])
        wfc.set_command_limits()
        assert wfc.command_limits() == (None, None)
        with pytest.raises(ValueError, match="num_actuators=4"):
            wfc.set_command_limits([0.0, 0.0])
        with pytest.raises(ValueError, match="must not exceed"):
            wfc.set_command_limits(1.0, 0.0)
        with pytest.raises(ValueError, match="NaN"):
            wfc.set_command_limits(float("nan"))
    finally:
        wfc.close()


@pytest.mark.parametrize("frame_delay", [0, 2])
def test_nonfinite_command_holds_the_last_shape(monkeypatch, frame_delay):
    """``np.clip`` passes NaN, so ``command_cap`` alone does not protect the device."""
    wfc = _limited_wfc(monkeypatch, command_cap=1.0, frame_delay=frame_delay)
    good = [0.1, 0.2, 0.3, 5.0]
    try:
        for _ in range(3):
            _apply(wfc, good)
        for bad in (np.nan, np.inf):
            for _ in range(3):
                shape = _apply(wfc, [0.0, bad, 0.0, 0.0])
                assert np.allclose(shape, [0.1, 0.2, 0.3, 1.0])
        status = wfc.safety_status()
        assert status["nonfinite_commands"] == 6
        assert any("not finite" in alert for alert in status["alerts"])

        for _ in range(3):
            shape = _apply(wfc, [0.0, 0.0, 0.0, 0.0])
        assert np.array_equal(shape, np.zeros(4))
        assert wfc.safety_status()["alerts"] == []
    finally:
        wfc.close()


def test_nonfinite_first_command_applies_the_flat_and_flat_must_be_finite(monkeypatch):
    wfc = _limited_wfc(monkeypatch)
    try:
        flat = np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32)
        wfc.set_flat(flat)
        assert np.array_equal(_apply(wfc, [np.nan] * 4), flat)
        with pytest.raises(ValueError, match="flat"):
            wfc.set_flat(np.array([0.0, np.nan, 0.0, 0.0]))
        assert np.array_equal(wfc.flat, flat)
    finally:
        wfc.close()
