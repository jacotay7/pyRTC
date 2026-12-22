"""Base optimization component for slow control-plane tuning tasks.

The optimizer layer in pyrtc is used for tasks such as loop gain tuning or
hardware-assisted aberration optimization. These workflows are intentionally
outside the steady-state real-time pipeline, which makes them a good fit for an
Optuna-based trial/study abstraction. Optuna is optional: install the
``optimize`` extra (``pip install 'pyrtcao[optimize]'``).
"""

import numpy as np

from pyrtc.logging_utils import get_logger
from pyrtc.component import Component
from pyrtc.utils import require_optional, set_from_config


logger = get_logger(__name__)


def _create_study():
    """Return a new maximizing Optuna study with the CMA-ES sampler."""

    optuna = require_optional("optuna", "optimize", "pyrtc.Optimizer")
    return optuna.create_study(direction="maximize", sampler=optuna.samplers.CmaEsSampler())


# Seconds a component may take to reload its calibration for a trial (loading an
# IM also recomputes the control matrix, which can exceed the RPC timeout).
RELOAD_TIMEOUT = 60.0


class _InProcessControl:
    """The control calls of a hard-RTC handle, for a component in this process.

    Offers ``run``, ``get_property`` and ``set_property`` like
    :class:`pyrtc.rpc.HardwareLauncher`, except that a failing call raises its
    own exception. ``timeout`` is accepted and has no effect.
    """

    def __init__(self, component) -> None:
        self.component = component

    def run(self, function, *args, timeout=None, **kwargs):
        result = getattr(self.component, function)(*args, **kwargs)
        return 1 if result is None else result

    def get_property(self, property):
        return getattr(self.component, property)

    def set_property(self, property, value, timeout=None):
        getattr(self.component, property)  # an unknown name is a mistake, as over RPC
        setattr(self.component, property, value)
        return 1


def component_control(component):
    """Return a handle with ``run``, ``get_property`` and ``set_property``.

    Hard-RTC handles have these methods and are returned as they are; a
    component in this process is wrapped. An optimizer written against the
    three calls therefore works in both modes.
    """

    if all(hasattr(component, name) for name in ("run", "get_property", "set_property")):
        return component
    return _InProcessControl(component)


class Optimizer(Component):
    """
    Abstract Optuna-backed optimization driver.

    ``Optimizer`` is meant to be subclassed by hardware- or algorithm-specific
    optimizers in :mod:`pyrtc.hardware`. The base class owns the Optuna study,
    default CMA-ES sampler choice, and the helper methods used to run a full
    study or advance one trial at a time.

    Subclasses are responsible for defining the objective function and for
    applying candidate parameters to the system under test.

    Attributes
    ----------
    name : str
        Name of the optimizer component.
    study : optuna.Study
        The Optuna study object, initialized with a CMA-ES sampler.
    num_steps : int
        Number of steps/trials to perform during optimization.

    Methods
    -------
    objective():
        Defines the objective function for the optimization.
    optimize():
        Performs the optimization process.
    apply_optimum():
        Applies the optimum values obtained from the optimization process.
    apply_trial(trial):
        Applies a given trial.
    apply_next():
        Requests and applies the next trial from the study.
    save_state():
        Returns what the trials will change, for ``restore_state``.
    restore_state(state):
        Undoes the trials when the optimization fails or is interrupted.
    """

    def __init__(self, conf) -> None:
        """
        Initialize the optimizer study and runtime configuration.

        Parameters
        ----------
        conf : dict
            Optimizer configuration. The base class uses ``num_steps`` while
            subclasses may require additional problem-specific keys.
            ``read_timeout`` limits how long a trial waits for each new
            metric value, in seconds (default 60).
        """
        try:
            self.name = "Optimizer"
            self.study = _create_study()
            self.num_steps = set_from_config(conf, "num_steps", 100)
            self.read_timeout = float(set_from_config(conf, "read_timeout", 60.0))

            super().__init__(conf)
            self.logger.info("Initialized optimizer num_steps=%s", self.num_steps)
        except Exception:
            logger.exception("Failed to initialize optimizer")
            raise

        return

    def objective(self):
        """
        Defines the objective function for the optimization.

        This method should be overridden by subclasses to provide the
        specific objective function for the optimization task.

        :return: The objective value to be optimized.
        """
        return

    def optimize(self):
        """
        Performs the optimization process.

        This method runs the optimization process using the defined objective
        function and the number of steps specified in the configuration.
        If a trial fails or the run is interrupted (Ctrl-C), the state from
        before the first trial is restored.
        """
        component_logger = getattr(self, "logger", logger)
        try:
            component_logger.info("Starting optimization for %s trials", self.num_steps)
            state = self.save_state()
            try:
                self.study.optimize(self.objective, n_trials=self.num_steps)
                self.apply_optimum()
            except BaseException:
                component_logger.warning("Optimization did not finish; restoring the old state")
                try:
                    self.restore_state(state)
                except Exception:
                    component_logger.exception("Failed to restore the state before optimization")
                raise
            component_logger.info("Completed optimization")
        except Exception:
            component_logger.exception("Failed during optimization")
            raise
        return

    def apply_optimum(self):
        """
        Applies the optimum values obtained from the optimization process.

        This method should be implemented to apply the optimal parameters
        found during the optimization to the system or component.
        """
        return

    def apply_trial(self, trial):
        """
        Applies a given trial.

        :param trial: The trial object containing the parameters to be applied.
        """
        return

    def save_state(self):
        """
        Return whatever the trials change, before the first trial runs.

        Override it together with ``restore_state``. The default saves nothing.
        """
        return None

    def restore_state(self, state):
        """
        Put back the state that ``save_state`` returned.

        Called when ``optimize`` fails or is interrupted, so the system is not
        left on the parameters of an arbitrary trial.
        """
        return

    def _save_loop_state(self, *properties):
        """Read ``properties`` and whether the loop runs, for ``_restore_loop_state``."""
        state = {name: self.loop.get_property(name) for name in (*properties, "running")}
        failed = [name for name, value in state.items() if value == -1]  # an RPC failure
        if failed:
            raise RuntimeError(f"Cannot read {failed} from the loop; is its process running?")
        return state

    def _restore_loop_state(self, state, reload=None):
        """Flatten the loop, put its properties back, and restart it if it was running."""
        properties = dict(state)
        running = properties.pop("running")
        self.loop.run("stop")
        for name, value in properties.items():
            self.loop.set_property(name, value)
        if reload:
            self.loop.run(reload, timeout=RELOAD_TIMEOUT)
        self.loop.run("flatten")
        if running:
            self.loop.run("start")

    def _read_new(self, name, stream):
        """Return the next value written to a scalar stream."""
        try:
            value = stream.read_new(timeout=self.read_timeout)
        except TimeoutError as exc:
            raise TimeoutError(
                f"No new value on the {name!r} stream in {self.read_timeout} s; "
                "is the component that writes it running?"
            ) from exc
        return float(np.asarray(value).ravel()[0])

    def _average_new(self, read, num_reads):
        """Average ``num_reads`` calls of ``read``, after discarding one.

        The first value after a trial is applied may come from an exposure
        that began before it.
        """
        read()
        return float(np.mean([read() for _ in range(num_reads)]))

    def apply_next(self):
        """
        Requests and applies the next trial from the study.

        This method obtains the next trial from the study and applies it
        using the apply_trial method.
        """
        component_logger = getattr(self, "logger", logger)
        try:
            trial = self.study.ask()
            component_logger.info("Applying next trial %s", trial)
            self.apply_trial(trial)
        except Exception:
            component_logger.exception("Failed to apply next optimization trial")
            raise
        return

    def reset_study(self):
        component_logger = getattr(self, "logger", logger)
        try:
            self.study = _create_study()
            component_logger.info("Reset optimizer study")
        except Exception:
            component_logger.exception("Failed to reset optimizer study")
            raise

        return
