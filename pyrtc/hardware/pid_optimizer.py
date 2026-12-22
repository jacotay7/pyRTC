"""PID gain optimizer for a running control loop.

The optimizer in this module tunes proportional, integral, and derivative loop
gains against a live performance metric exposed through shared memory. It is a
slow control-plane tool rather than a real-time component and is intended for
supervised commissioning or laboratory retuning.
"""

import numpy as np

from pyrtc.logging_utils import get_logger
from pyrtc.optimizer import Optimizer, component_control
from pyrtc.streams import open_stream
from pyrtc.utils import set_from_config


logger = get_logger(__name__)


class PIDOptimizer(Optimizer):
    """Optuna-based tuner for PID-style loop gains.

    The optimizer evaluates candidate ``p_gain``, ``i_gain``, and ``d_gain``
    settings by applying them to an existing loop object, restarting the loop,
    and averaging several measurements from shared-memory telemetry. It can also
    mirror the proportional gain into ``leaky_gain`` when operating in a POL-like
    configuration.
    """

    def __init__(self, conf, loop) -> None:
        try:
            super().__init__(conf)
            self.loop = component_control(loop)

            self.mode = "strehl"
            self.strehl_shm = open_stream(self.input_stream_name("strehl"), readonly=True)
            self.tip_tilt_shm = open_stream(self.input_stream_name("tiptilt"), readonly=True)
            self.max_p_gain = set_from_config(conf, "max_p_gain", 0.5)
            self.max_i_gain = set_from_config(conf, "max_i_gain", 0.05)
            self.max_d_gain = set_from_config(conf, "max_d_gain", 0.05)
            self.num_reads = set_from_config(conf, "num_reads", 5)
            self.is_pol = False
            self.register_input_stream("strehl", self.strehl_shm)
            self.register_input_stream("tiptilt", self.tip_tilt_shm)
            self.logger.info(
                "Initialized PID optimizer mode=%s num_reads=%s", self.mode, self.num_reads
            )
        except Exception:
            logger.exception("Failed to initialize PID optimizer")
            raise

    def objective(self, trial):
        try:
            self.apply_trial(trial)
            self.loop.run("stop")
            for _ in range(10):
                self.loop.run("flatten")
            self.loop.run("start")

            score = self._average_new(self._read_metric, self.num_reads)
            self.logger.info("Evaluated PID trial mode=%s score=%s", self.mode, score)
            return score
        except Exception:
            self.logger.exception("Failed while evaluating PID trial")
            raise

    def _read_metric(self):
        strehl = self._read_new("strehl", self.strehl_shm)
        if self.mode == "tiptilt":
            return strehl - float(np.asarray(self.tip_tilt_shm.read()).ravel()[0])
        return strehl

    def save_state(self):
        return self._save_loop_state("p_gain", "i_gain", "d_gain", "leaky_gain")

    def restore_state(self, state):
        self._restore_loop_state(state)

    def apply_trial(self, trial):
        try:
            self.loop.set_property("p_gain", trial.suggest_float("p_gain", 0, self.max_p_gain))
            self.loop.set_property("i_gain", trial.suggest_float("i_gain", 0, self.max_i_gain))
            self.loop.set_property("d_gain", trial.suggest_float("d_gain", 0, self.max_d_gain))

            if self.is_pol:
                self.loop.set_property("leaky_gain", self.loop.get_property("p_gain"))
            self.logger.info("Applied PID optimizer trial is_pol=%s", self.is_pol)
        except Exception:
            self.logger.exception("Failed to apply PID optimizer trial")
            raise

        return super().apply_trial(trial)

    def apply_optimum(self):
        try:
            super().apply_optimum()
            self.loop.set_property("p_gain", self.study.best_params["p_gain"])
            self.loop.set_property("i_gain", self.study.best_params["i_gain"])
            self.loop.set_property("d_gain", self.study.best_params["d_gain"])

            if self.is_pol:
                self.loop.set_property("leaky_gain", self.loop.get_property("p_gain"))
            self.logger.info("Applied optimum PID gains is_pol=%s", self.is_pol)
        except Exception:
            self.logger.exception("Failed to apply optimum PID gains")
            raise

        return
