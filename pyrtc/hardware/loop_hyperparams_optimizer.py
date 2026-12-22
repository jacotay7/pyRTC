"""Loop hyperparameter optimizer.

The optimizer in this module tunes coarse loop-level control settings such as
gain, leak, and the number of dropped modes. It is intended for calibration and
commissioning workflows where operators want to search a small parameter space
around a known-stable reconstructor.
"""

from pyrtc.logging_utils import get_logger
from pyrtc.optimizer import RELOAD_TIMEOUT, Optimizer, component_control
from pyrtc.streams import open_stream
from pyrtc.utils import set_from_config


logger = get_logger(__name__)


class LoopOptimizer(Optimizer):
    """Optimizer for high-level AO loop hyperparameters.

    This class evaluates candidate integrator-style loop settings against the
    shared-memory Strehl stream. It is broader than ``PIDOptimizer`` because it
    includes reconstructor-side parameters, such as mode truncation, that require
    reloading the interaction matrix after each trial.
    """

    def __init__(self, conf, loop) -> None:
        try:
            super().__init__(conf)
            self.loop = component_control(loop)

            self.strehl_shm = open_stream(self.input_stream_name("strehl"), readonly=True)
            self.min_gain = set_from_config(conf, "min_gain", 0.3)
            self.max_gain = set_from_config(conf, "max_gain", 0.6)
            self.max_leak = set_from_config(conf, "max_leak", 0.1)
            self.max_dropped_modes = set_from_config(conf, "max_dropped_modes", 50)
            self.num_reads = set_from_config(conf, "num_reads", 5)
            self.register_input_stream("strehl", self.strehl_shm)
            self.logger.info(
                "Initialized loop optimizer min_gain=%s max_gain=%s max_leak=%s max_dropped_modes=%s num_reads=%s",
                self.min_gain,
                self.max_gain,
                self.max_leak,
                self.max_dropped_modes,
                self.num_reads,
            )
        except Exception:
            logger.exception("Failed to initialize loop optimizer")
            raise

    def objective(self, trial):
        try:
            self.apply_trial(trial)
            self.loop.run("stop")
            for _ in range(10):
                self.loop.run("flatten")
            self.loop.run("start")

            score = self._average_new(
                lambda: self._read_new("strehl", self.strehl_shm), self.num_reads
            )
            self.logger.info("Evaluated loop optimizer trial score=%s", score)
            return score
        except Exception:
            self.logger.exception("Failed while evaluating loop optimizer trial")
            raise

    def save_state(self):
        return self._save_loop_state("num_dropped_modes", "gain", "leaky_gain")

    def restore_state(self, state):
        self._restore_loop_state(state, reload="load_im")

    def apply_trial(self, trial):
        try:
            self.loop.set_property(
                "num_dropped_modes",
                trial.suggest_int("num_dropped_modes", 0, self.max_dropped_modes),
            )
            self.loop.set_property(
                "gain", trial.suggest_float("gain", self.min_gain, self.max_gain)
            )
            self.loop.set_property(
                "leaky_gain", trial.suggest_float("leaky_gain", 0, self.max_leak)
            )
            self.loop.run("load_im", timeout=RELOAD_TIMEOUT)
            self.logger.info("Applied loop optimizer trial")
        except Exception:
            self.logger.exception("Failed to apply loop optimizer trial")
            raise

        return super().apply_trial(trial)

    def apply_optimum(self):
        try:
            super().apply_optimum()

            self.loop.set_property("num_dropped_modes", self.study.best_params["num_dropped_modes"])
            self.loop.set_property("gain", self.study.best_params["gain"])
            self.loop.set_property("leaky_gain", self.study.best_params["leaky_gain"])

            self.loop.run("load_im", timeout=RELOAD_TIMEOUT)
            self.logger.info("Applied optimum loop hyperparameters")
        except Exception:
            self.logger.exception("Failed to apply optimum loop hyperparameters")
            raise
        return
