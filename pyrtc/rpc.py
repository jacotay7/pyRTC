"""Hard-RTC control-plane RPC for pyrtc.

``HardwareLauncher`` (RTC side) and ``Listener`` (child side) exchange
newline-delimited JSON messages over a localhost socket to control
hardware-facing child processes.
"""

from __future__ import annotations

import json
import math
import os
import secrets
import socket
import sys
import threading
import time
from pathlib import Path

from subprocess import DEVNULL, Popen, TimeoutExpired

import numpy as np

from pyrtc.logging_utils import ensure_logging_configured, get_logger
from pyrtc.utils import bind_socket

logger = get_logger(__name__)

# Version of the launcher/listener message envelope. Bump when the message
# format changes incompatibly; both sides reject mismatched versions.
PROTOCOL_VERSION = 2

# The launcher gives its child a random token in this variable. The first
# message on a connection must carry it, so each side knows its peer.
PYRTC_RPC_TOKEN_ENV = "PYRTC_RPC_TOKEN"

# Seconds to wait for a child to: come up (constructors may compile kernels or
# connect to a device), answer the first message, close its component and
# exit, and exit after SIGTERM.
DEFAULT_LAUNCH_TIMEOUT = 120.0
HELLO_TIMEOUT = 5.0
SHUTDOWN_TIMEOUT = 10.0
TERMINATE_TIMEOUT = 5.0


class RpcError(RuntimeError):
    """An RPC request that failed, raised when ``raise_errors`` is set."""


def _coerce_int(value):
    """``int(value)``, refusing to drop a fractional part."""

    if isinstance(value, (float, np.floating)) and not float(value).is_integer():
        raise ValueError(f"{value!r} is not an integer, and the current value is one")
    return int(value)


def _coerce_array(current, value):
    """``value`` as an array of ``current``'s shape and dtype."""

    array = np.asarray(value)
    if array.shape != current.shape:
        raise ValueError(f"expected an array of shape {current.shape}, got {array.shape}")
    converted = array.astype(current.dtype)
    if current.dtype.kind in "iub" and not np.array_equal(converted, array):
        raise ValueError(f"values do not fit the current dtype {current.dtype}")
    return converted


def _coerce_property_value(current, value):
    """Coerce an RPC-provided value onto the type of the current property.

    JSON round-trips lose Python types, so the listener re-types incoming
    values against the property's current value. Unlike a bare
    ``type(current)(value)``, this handles bools (``bool("False")`` is
    ``True``) and leaves the raw value alone when the current value is
    ``None`` or no sensible coercion exists. A conversion that would lose
    information (0.5 onto an integer, a different array shape) raises
    ``ValueError`` instead.
    """

    if current is None:
        return value
    if isinstance(current, np.ndarray):
        return _coerce_array(current, value)
    if isinstance(current, (bool, np.bool_)):
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)):
            return bool(value)
        if isinstance(value, str):
            lowered = value.strip().lower()
            if lowered in ("true", "1", "yes", "on"):
                return True
            if lowered in ("false", "0", "no", "off"):
                return False
            raise ValueError(f"cannot interpret {value!r} as a boolean")
        raise ValueError(f"cannot interpret {value!r} as a boolean")
    if isinstance(current, int):
        return _coerce_int(value)
    if isinstance(current, np.integer):
        return type(current)(_coerce_int(value))
    if isinstance(current, float):
        return float(value)
    if isinstance(current, np.floating):
        return type(current)(value)
    if isinstance(current, str):
        return str(value)
    if isinstance(current, (list, tuple)):
        return type(current)(value)
    return value


def _json_safe(value):
    """Return ``value`` with NumPy scalars and arrays (also nested ones) as JSON types.

    Raises ``TypeError`` for a value JSON cannot carry.
    """

    if value is None or type(value) in (bool, int, float, str):
        return value
    if isinstance(value, dict):
        return {
            key if isinstance(key, str) else str(_json_safe(key)): _json_safe(item)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_json_safe(item) for item in value]
    if isinstance(value, os.PathLike):
        return os.fspath(value)
    # NumPy scalars and arrays, and torch tensors.
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        value = tolist()
    json.dumps(value)
    return value


def _public_member_error(kind: str, name) -> str | None:
    """Return an error string if ``name`` may not be accessed over RPC.

    Only public attribute names are reachable: the name must be a non-empty
    string that does not start with ``_``. This rejects private (``_x``) and
    dunder (``__class__``, ``__dict__``, ...) attributes, which would otherwise
    let a caller walk from the hardware object to arbitrary interpreter state.
    """

    if not isinstance(name, str) or not name:
        return f"{kind} name must be a non-empty string, got {name!r}"
    if name.startswith("_"):
        return f"{kind} '{name}' is private; only public names are accessible over RPC"
    return None


def _socket_send_json(sock: socket.socket, message: dict) -> None:
    payload = json.dumps(message, separators=(",", ":")) + "\n"
    sock.sendall(payload.encode("utf-8"))


class _JsonReader:
    """Reads newline-delimited JSON messages from one socket.

    Bytes stay buffered across a timeout, so a message that arrives in two
    parts is not lost, and a malformed line is consumed before it raises.
    """

    def __init__(self) -> None:
        self.buffer = b""

    def read(self, sock: socket.socket):
        while True:
            line, separator, rest = self.buffer.partition(b"\n")
            if separator:
                self.buffer = rest
                if line.strip():
                    return json.loads(line)
                continue
            chunk = sock.recv(65536)
            if not chunk:
                raise ConnectionError("socket closed")
            self.buffer += chunk


_SINGLE_THREAD_ENV = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


class HardwareLauncher:
    """Launch and supervise a hardware-side child process.

    The launcher is the client-side helper for pyrtc's hard-RTC deployment
    model. It starts a Python subprocess, waits for the child to expose a socket
    listener, and then sends simple JSON messages to get or set properties,
    invoke helper methods, or request shutdown.

    Logging-related environment variables are propagated so parent and child
    processes share the same operator-facing logging policy. The child's
    standard output goes to the launcher's.

    ``timeout`` bounds each request in seconds (``None`` waits). A request
    that times out may still be running in the child; its late reply is
    recognised by its id and dropped.

    A failed request returns ``-1``, logs a warning and sets
    :attr:`last_error`. Set :attr:`raise_errors` to ``True`` to get an
    :class:`RpcError` instead, since a property may also hold ``-1``.

    :meth:`launch` raises when the child exits during start-up or is not
    ready within :attr:`launch_timeout` seconds.
    """

    # Runs the config section named by ``--section``; see launch_component.
    SECTION_COMMAND = "from pyrtc.manager import launch_section; launch_section()"

    def __init__(self, hardware_file, config_file, port, timeout=None, raise_errors=False) -> None:
        self.hardware_file = hardware_file
        self.command = [sys.executable, hardware_file, "-c", f"{config_file}", "-p", f"{port}"]
        #: Config section to run. When set, the child constructs that section's
        #: class from the config instead of running ``hardware_file`` as a script.
        self.section = None
        self.running = False
        self.process = None
        self.process_socket = None
        # Client configuration
        self.host = "127.0.0.1"  # localhost
        self.port = port
        self.timeout = timeout
        self.launch_timeout = DEFAULT_LAUNCH_TIMEOUT
        self.last_launch_time = None
        self.last_contact_time = None
        self.last_error = None
        self.raise_errors = bool(raise_errors)
        self._reader = _JsonReader()
        self._request_id = 0
        # Serializes requests across threads so the manager's health checks
        # can't interleave with user-driven get/set calls.
        self._rpc_lock = threading.Lock()

        return

    @property
    def pid(self) -> int | None:
        return getattr(self.process, "pid", None)

    def is_process_alive(self) -> bool:
        return self.process is not None and self.process.poll() is None

    @staticmethod
    def _discover_pythonpath_root(hardware_file: str) -> str | None:
        script_path = Path(hardware_file).resolve()
        for parent in (script_path.parent, *script_path.parents):
            if (parent / "pyproject.toml").exists() and (parent / "pyrtc").is_dir():
                return str(parent)
        return None

    def launch(self):
        ensure_logging_configured(
            app_name="pyrtc-hardware-launcher", component_name=self.hardware_file
        )
        if not self.running:
            logger.info("Launching process %s", self.hardware_file)
            child_env = os.environ.copy()
            # Hard-RTC children run one component each; keep their numeric
            # libraries single-threaded unless the user chose otherwise, so
            # workers don't oversubscribe cores (see the performance docs).
            for variable in _SINGLE_THREAD_ENV:
                child_env.setdefault(variable, "1")
            pythonpath_root = self._discover_pythonpath_root(self.hardware_file)
            if pythonpath_root is not None:
                existing_pythonpath = child_env.get("PYTHONPATH", "")
                if existing_pythonpath:
                    child_env["PYTHONPATH"] = f"{pythonpath_root}{os.pathsep}{existing_pythonpath}"
                else:
                    child_env["PYTHONPATH"] = pythonpath_root
            command = self.command
            if self.section is not None:
                command = [command[0], "-c", self.SECTION_COMMAND, "-s", self.section, *command[2:]]
                # The config may name classes only this process's path finds
                # (modules next to the user's script); the child reads it too.
                child_env["PYTHONPATH"] = os.pathsep.join(path or os.getcwd() for path in sys.path)
            token = secrets.token_hex(16)
            child_env[PYRTC_RPC_TOKEN_ENV] = token
            # stdout is inherited, not piped: nobody reads a pipe, and a child
            # that filled it (SDK banners, prints) would block for good.
            self.process = Popen(command, stdin=DEVNULL, env=child_env)
            self.last_launch_time = time.time()
            self.last_error = None
            try:
                self._connect(token)
            except BaseException:
                self._end_process()
                raise
            self.running = True
            logger.info("Connected to child process socket")
            self.last_contact_time = time.time()

        return

    def _connect(self, token: str) -> None:
        """Connect to the child, or raise if it exits or takes too long.

        The child proves its identity by accepting ``token``, which only it
        was given: another process may be listening on the port.
        """

        logger.info("Waiting for process at %s:%s", self.host, self.port)
        deadline = time.monotonic() + self.launch_timeout
        hello = {"type": "hello", "token": token, "protocol": PROTOCOL_VERSION}
        while True:
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            reader = _JsonReader()
            try:
                sock.settimeout(HELLO_TIMEOUT)
                sock.connect((self.host, self.port))
                _socket_send_json(sock, hello)
                reply = reader.read(sock)
                if isinstance(reply, dict) and reply.get("status") == "OK":
                    self.process_socket = sock
                    self._reader = reader
                    return
                logger.debug("%s:%s is not our child: %s", self.host, self.port, reply)
            except (OSError, ValueError) as exc:
                logger.debug("Child is not ready: %s", exc)
            sock.close()
            exit_code = self.process.poll()
            if exit_code is not None:
                raise RuntimeError(
                    f"{self.hardware_file} exited with code {exit_code} during start-up; "
                    "its log output says why"
                )
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"{self.hardware_file} did not accept a connection on port {self.port} "
                    f"within {self.launch_timeout:g} s"
                )
            time.sleep(0.05)

    def shutdown(self):
        """Ask the child to close its component and exit, and wait until it has.

        A child that does not answer or does not exit is terminated, then
        killed, so none is left holding its device.
        """

        message = {"type": "shutdown", "protocol": PROTOCOL_VERSION}
        result = -1
        try:
            if self.busy:
                logger.warning("%s is still busy with a request", self.hardware_file)
            else:
                result = self._request(message, timeout=SHUTDOWN_TIMEOUT)
        except RpcError as exc:
            logger.warning("RPC %s", exc)
        finally:
            self._close_socket()
            self._end_process(grace=SHUTDOWN_TIMEOUT if result != -1 else 0.0)
        return result

    def get_property(self, property):
        message = {"type": "get", "property": property, "protocol": PROTOCOL_VERSION}
        return self.write_and_read(message)

    def set_property(self, property, value, timeout=None):
        message = {
            "type": "set",
            "property": property,
            "value": value,
            "protocol": PROTOCOL_VERSION,
        }
        return self.write_and_read(message, timeout=timeout)

    def run(self, function, *args, timeout=None, **kwargs):
        """Invoke a method on the remote component.

        Returns the method's return value when the child reports one (it must
        be JSON-serializable), otherwise ``1`` for success; see the class
        docstring for failures. ``timeout`` replaces the launcher's timeout for
        this call only (it is not passed on) — long-running calls such as
        ``compute_im`` need more than the default RPC timeout. Other keyword
        arguments go to the method.
        """
        message = {
            "type": "run",
            "function": function,
            "args": list(args),
            "protocol": PROTOCOL_VERSION,
        }
        if kwargs:
            message["kwargs"] = kwargs
        return self.write_and_read(message, timeout=timeout)

    @property
    def busy(self) -> bool:
        """Whether a request is waiting for its reply (e.g. a long ``run``)."""

        return self._rpc_lock.locked()

    def write_and_read(self, message, *, timeout=None):
        """Send one request and return its result; failures as in the class docstring."""

        try:
            return self._request(message, timeout=timeout)
        except RpcError as exc:
            if self.raise_errors:
                raise
            logger.warning("RPC %s", exc)
            return -1

    def _request(self, message, *, timeout=None):
        """Send one request and return its result, or raise :class:`RpcError`."""

        name = message.get("function", message.get("property", ""))
        label = f"{message.get('type')} {name}".strip()
        timeout = self.timeout if timeout is None else timeout
        limit = math.inf if timeout is None else float(timeout)
        # A long call holds the lock until its reply; do not wait for all of it.
        if not self._rpc_lock.acquire(timeout=-1 if limit == math.inf else max(limit, 1.0)):
            raise RpcError(f"{label} failed: another request is still in progress")
        try:
            reply = self._exchange(message, limit)
        except Exception as exc:
            self.last_error = str(exc) or type(exc).__name__
            raise RpcError(f"{label} failed: {self.last_error}") from exc
        finally:
            self._rpc_lock.release()

        if not isinstance(reply, dict) or reply.get("status") not in ("OK", "BAD"):
            self.last_error = "invalid launcher reply"
            raise RpcError(f"{label} failed: {self.last_error}")
        if reply["status"] == "BAD":
            self.last_error = str(reply.get("error", "child process returned BAD status"))
            raise RpcError(f"{label} failed: {self.last_error}")
        self.last_contact_time = time.time()
        self.last_error = None
        return reply.get("property", 1)

    def _exchange(self, message, limit: float):
        """Write ``message`` and return the reply that carries its id."""

        if not self.running:
            raise ConnectionError("not connected to a child process")
        self._request_id += 1
        request_id = self._request_id
        deadline = time.monotonic() + limit
        self._set_deadline(deadline)
        self.write(_json_safe({**message, "id": request_id}))
        while True:
            self._set_deadline(deadline)
            reply = self.read()
            # A reply to an earlier request that timed out is stale. A reply
            # without an id answers a request the child could not read.
            if not isinstance(reply, dict) or reply.get("id", request_id) == request_id:
                return reply

    def _set_deadline(self, deadline: float) -> None:
        """Let the socket block until ``deadline`` (only called under the lock)."""

        if self.process_socket is None:
            return
        if deadline == math.inf:
            self.process_socket.settimeout(None)
            return
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("timed out")
        self.process_socket.settimeout(remaining)

    def write(self, message):
        _socket_send_json(self.process_socket, message)
        return

    def read(self):
        return self._reader.read(self.process_socket)

    def close(self, *, force: bool = False) -> None:
        """Drop the connection; with ``force``, end the child process as well."""

        self._close_socket()
        if force:
            self._end_process()
        self.process = None

    def _close_socket(self) -> None:
        self.running = False
        if self.process_socket is None:
            return
        try:
            # Wakes a request blocked on the socket in another thread.
            self.process_socket.shutdown(socket.SHUT_RDWR)
        except Exception:
            pass
        try:
            self.process_socket.close()
        except Exception:
            logger.debug("Failed to close process socket for %s", self.hardware_file, exc_info=True)
        self.process_socket = None

    def _end_process(self, *, grace: float = 0.0) -> None:
        """Wait up to ``grace`` seconds for the child to exit, then make it."""

        process, self.process = self.process, None
        if process is None or process.poll() is not None:
            return
        if grace > 0:
            try:
                process.wait(timeout=grace)
                return
            except TimeoutExpired:
                pass
        logger.warning("Terminating child process %s (pid %s)", self.hardware_file, process.pid)
        # launch_component turns SIGTERM into a normal exit, which closes the
        # component; the wait gives it time for that.
        process.terminate()
        try:
            process.wait(timeout=TERMINATE_TIMEOUT)
        except TimeoutExpired:
            logger.warning("Killing child process %s (pid %s)", self.hardware_file, process.pid)
            process.kill()
            process.wait(timeout=TERMINATE_TIMEOUT)

    def health_check(self, *, timeout=None) -> dict:
        """Ask the child for its health; the manager's supervisor calls this.

        Besides ``state`` and ``error``, the result has ``unresponsive`` set
        when the child did not answer, and in ``failing`` the worker functions
        that raise and in ``counters`` its counters (see
        :meth:`pyrtc.component.Component.health_status`).
        """

        if not self.is_process_alive():
            exit_code = None if self.process is None else self.process.poll()
            return {
                "state": "failed",
                "pid": self.pid,
                "last_contact_time": self.last_contact_time,
                "error": f"child process exited with code {exit_code}",
            }

        if self.busy:
            # The child answers one request at a time; a long call such as
            # compute_im is not a fault, and waiting would block the manager.
            return {
                "state": "running",
                "pid": self.pid,
                "last_contact_time": self.last_contact_time,
                "error": None,
            }

        health = {"state": "degraded", "pid": self.pid, "error": None}
        try:
            status = self._request(
                {"type": "health", "protocol": PROTOCOL_VERSION}, timeout=timeout
            )
        except RpcError as exc:
            health.update(error=str(exc), unresponsive=True)
        else:
            if not status["running"]:
                health["error"] = "component reported running=False"
            else:
                health.update(state="running", failing=status["failing"])
            health["counters"] = status.get("counters")
        health["last_contact_time"] = self.last_contact_time
        return health


class Listener:
    """Server-side control socket for a launched hardware object.

    ``Listener`` is the child-process counterpart to :class:`HardwareLauncher`.
    It binds a localhost socket, accepts the RTC-side connection, and services a
    narrow JSON RPC surface for property access, method calls, and clean
    shutdown.

    Trust model: the socket is bound to ``127.0.0.1`` only and serves one
    connection. A child started by :class:`HardwareLauncher` accepts only the
    launcher, which holds a random token; a script started by hand has no
    token and accepts the first process that connects. To limit what such a caller can do, ``get``, ``set``
    and ``run`` only accept public attribute names: names starting with ``_``
    (private and dunder attributes) are rejected with a ``BAD`` reply, ``run``
    only calls callables, and ``set`` refuses to overwrite methods. Do not
    expose the port beyond localhost.
    """

    def __init__(self, hardware, port) -> None:
        self.hardware = hardware
        self.running = True
        self.host = "127.0.0.1"  # localhost
        self.port = port

        # Not inherited by processes the component starts.
        token = os.environ.pop(PYRTC_RPC_TOKEN_ENV, None)
        server_socket = bind_socket(self.host, self.port)
        server_socket.listen()
        logger.info(
            "%s: awaiting RTC connection", getattr(hardware, "name", type(hardware).__name__)
        )
        # Connect to the RTC process that spawned you
        self._reader = _JsonReader()
        while True:
            self.RTCsocket, self.RTCaddress = server_socket.accept()
            if token is None or self._accept_hello(token):
                break
            self.RTCsocket.close()
        server_socket.close()

        self.OKMessage = {"status": "OK", "protocol": PROTOCOL_VERSION}
        self.BadMessage = {"status": "BAD", "protocol": PROTOCOL_VERSION}

        return

    def _accept_hello(self, token: str) -> bool:
        """Whether the new connection's first message carries ``token``."""

        self._reader = _JsonReader()
        try:
            self.RTCsocket.settimeout(HELLO_TIMEOUT)
            hello = self.read()
            accepted = isinstance(hello, dict) and secrets.compare_digest(
                str(hello.get("token", "")), token
            )
            reply = {"status": "OK" if accepted else "BAD", "protocol": PROTOCOL_VERSION}
            if not accepted:
                reply["error"] = "this listener belongs to another launcher"
            self.write(reply)
            self.RTCsocket.settimeout(None)
        except (OSError, ValueError):
            accepted = False
        if not accepted:
            logger.warning("Refused a connection from %s", self.RTCaddress)
        return accepted

    def _bad(self, error: str) -> dict:
        message = dict(self.BadMessage)
        message["error"] = str(error)
        return message

    def handle_request(self, request) -> dict:
        """Dispatch one RPC request dict and return the reply dict.

        Separated from socket I/O so the dispatch logic is directly
        testable. Never raises: failures produce a BAD reply carrying an
        ``error`` string. The reply repeats the request's ``id``.
        """

        reply = self._dispatch(request)
        if isinstance(request, dict) and "id" in request:
            reply["id"] = request["id"]
        return reply

    def _dispatch(self, request) -> dict:
        if not isinstance(request, dict) or "type" not in request:
            logger.error("Listener request missing type field: %s", request)
            return self._bad("request missing 'type' field")

        protocol = request.get("protocol", PROTOCOL_VERSION)
        if protocol != PROTOCOL_VERSION:
            logger.error(
                "Listener protocol mismatch: got %s, expected %s", protocol, PROTOCOL_VERSION
            )
            return self._bad(
                f"protocol version mismatch: got {protocol}, expected {PROTOCOL_VERSION}"
            )

        request_type = request["type"]
        if request_type == "shutdown":
            try:
                close = getattr(self.hardware, "close", None)
                if callable(close):
                    close()
                else:
                    self.hardware.__del__()
                self.running = False
                return dict(self.OKMessage)
            except Exception as exc:
                logger.exception("Listener shutdown request failed")
                return self._bad(f"shutdown failed: {exc}")

        if request_type == "health":
            message = dict(self.OKMessage)
            try:
                health_status = getattr(self.hardware, "health_status", None)
                if callable(health_status):
                    message["property"] = _json_safe(health_status())
                else:  # not a Component, e.g. a simulator started by hand
                    running = bool(getattr(self.hardware, "running", True))
                    message["property"] = {"running": running, "failing": {}}
            except Exception as exc:
                logger.exception("Listener health request failed")
                return self._bad(f"health failed: {exc}")
            return message

        if request_type == "get":
            property_name = request.get("property")
            error = _public_member_error("property", property_name)
            if error is not None:
                logger.warning("Listener rejected get request: %s", error)
                return self._bad(error)
            try:
                value = getattr(self.hardware, property_name)
                message = dict(self.OKMessage)
                message["property"] = _json_safe(value)
                return message
            except Exception as exc:
                logger.exception("Listener get request failed for %s", property_name)
                return self._bad(f"get '{property_name}' failed: {exc}")

        if request_type == "set":
            property_name = request.get("property")
            error = _public_member_error("property", property_name)
            if error is not None:
                logger.warning("Listener rejected set request: %s", error)
                return self._bad(error)
            try:
                current = getattr(self.hardware, property_name)
                if callable(current):
                    return self._bad(
                        f"set '{property_name}' failed: it is a method, not a property"
                    )
                coerced = _coerce_property_value(current, request["value"])
                setattr(self.hardware, property_name, coerced)
                return dict(self.OKMessage)
            except Exception as exc:
                logger.exception("Listener set request failed for %s", property_name)
                return self._bad(f"set '{property_name}' failed: {exc}")

        if request_type == "run":
            function_name = request.get("function")
            error = _public_member_error("function", function_name)
            if error is not None:
                logger.warning("Listener rejected run request: %s", error)
                return self._bad(error)
            try:
                args = request.get("args", [])
                if not isinstance(args, list):
                    return self._bad("'args' must be a list")
                kwargs = request.get("kwargs", {})
                if not isinstance(kwargs, dict):
                    return self._bad("'kwargs' must be a mapping")
                function = getattr(self.hardware, function_name)
                if not callable(function):
                    return self._bad(f"run '{function_name}' failed: attribute is not callable")
                result = function(*args, **kwargs)
                message = dict(self.OKMessage)
                if result is not None:
                    try:
                        message["property"] = _json_safe(result)
                    except (TypeError, ValueError):
                        logger.debug(
                            "Dropping non-JSON-serializable result of %s: %r",
                            function_name,
                            type(result),
                        )
                return message
            except Exception as exc:
                logger.exception("Listener run request failed for %s", function_name)
                return self._bad(f"run '{function_name}' failed: {exc}")

        logger.error("Unknown listener request type: %s", request_type)
        return self._bad(f"unknown request type: {request_type}")

    def listen(self):
        try:
            request = self.read()
        except (ConnectionError, OSError):
            logger.info("RTC connection closed; stopping listener")
            self.running = False
            return
        except Exception as exc:
            logger.exception("Failed to read listener request")
            reply = self._bad(f"unreadable request: {exc}")
        else:
            reply = self.handle_request(request)
        try:
            self.write(reply)
        except (ConnectionError, OSError):
            logger.info("RTC connection closed before reply was sent; stopping listener")
            self.running = False

    def write(self, message):
        _socket_send_json(self.RTCsocket, message)
        return

    def read(self):
        return self._reader.read(self.RTCsocket)
