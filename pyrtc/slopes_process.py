"""Slope-processing kernels and the pyrtc slope extraction component.

This module turns wavefront-sensor camera frames into the residual slope or
signal vectors consumed by the AO loop. It includes optimized CPU and GPU
helpers for pyramid and Shack-Hartmann processing plus the ``SlopesProcess``
component that manages calibration data and SHM publication.
"""

import threading
import time

import numpy as np
from typing import Any
import numba
from numba import jit, prange

from pyrtc.calibration import (
    CalibrationError,
    image_from_legacy,
    load_component_calibration,
    normalize_legacy_calibration,
    save_calibration,
    shwfs_ref_slopes_from_legacy,
    slope_map_from_legacy,
)
from pyrtc.logging_utils import get_logger
from pyrtc.manager import launch_component
from pyrtc.streams import clear_shms, create_stream, gpu_torch_available, open_stream
from pyrtc.component import Component
from pyrtc.utils import (
    pyplot,
    compute_fwhm_dark_subtracted_image,
    generate_circular_aperture_mask,
    set_from_config,
    shwfs_geometry,
)

logger = get_logger(__name__)


PYWFS_NORMALIZATION_EPS = np.float32(1e-12)


def _host_array(value) -> np.ndarray:
    """Return ``value`` as a NumPy array, copying torch tensors to the host."""

    if isinstance(value, np.ndarray):
        return value
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def compute_slopes_pywfs_torch(
    image: Any,
    p1_mask: Any,
    p2_mask: Any,
    p3_mask: Any,
    p4_mask: Any,
    num_pixels_in_pupils: int,
    slopes: Any,
    ref_slopes: Any,
):
    """Compute normalized pyramid-WFS slopes on a torch device.

    The function extracts the four pupil images selected by the provided masks,
    forms differential x/y slope channels, normalizes by the mean total pupil
    flux, and subtracts the stored reference slopes.

    Each ``p*_mask`` may be a boolean mask over the flattened image or an
    integer index tensor of the selected pixels (row-major order, as
    ``torch.nonzero`` returns). Index tensors avoid the per-frame
    boolean-mask compaction and are what ``SlopesProcess`` caches.
    """

    if not gpu_torch_available():
        raise ImportError(
            "compute_slopes_pywfs_torch requires PyTorch. Install with 'pip install pyrtc[gpu]' or 'pip install torch'."
        )

    import torch

    # Ensure the image is in float format
    image = image.to(torch.float32)

    # Mask pupils out of the image
    p1 = image[p1_mask]
    p2 = image[p2_mask]
    p3 = image[p3_mask]
    p4 = image[p4_mask]

    # Sum pupils, saving partial sums to avoid recomputing later
    tmp1 = p1 + p2
    tmp2 = p3 + p4

    # Compute X slopes
    slopes[:num_pixels_in_pupils] = tmp1 - tmp2

    # Compute Y slopes
    slopes[num_pixels_in_pupils:] = (p1 + p3) - (p2 + p4)

    # Normalize slopes only when there is measurable pupil flux. Select on the
    # device rather than branching on the value, which would force a host sync.
    mean_flux = torch.mean(tmp1 + tmp2)
    dark = torch.abs(mean_flux) <= float(PYWFS_NORMALIZATION_EPS)
    normalized = slopes / torch.where(dark, torch.ones_like(mean_flux), mean_flux) - ref_slopes
    return torch.where(dark, torch.zeros_like(normalized), normalized)


class _PywfsCudaGraph:
    """:func:`compute_slopes_pywfs_torch` captured as one CUDA graph.

    Eagerly, the torch PYWFS path issues about 15 small kernel launches per
    frame, and their host-side cost (20-30 us each on an Arm host) dwarfed
    the GPU work (#64 removed the uploads, not the launches). Replaying one
    graph runs the same kernels, so the slopes are bit-identical; capture
    checks that on a random frame and raises otherwise, so the caller can
    fall back to the eager path.

    The graph owns its input, scratch and reference buffers and is tied to
    the pupil indices, the image shape and dtype, and the device. New
    reference slopes are copied into its reference buffer (no recapture).
    Work runs on a private CUDA stream; :meth:`run` makes the caller's
    current stream wait for it, so results can be used (``.cpu()``, stream
    writes) as usual. The returned tensor is the graph's static output and is
    overwritten by the next :meth:`run`.
    """

    WARMUP_ITERS = 3

    def __init__(self, torch, device, image_shape, image_dtype, indices, num_pixels_in_pupils):
        self._torch = torch
        self.device = torch.device(device)
        self._indices = indices
        self._num_pixels = int(num_pixels_in_pupils)
        self._stream = torch.cuda.Stream(device=self.device)
        self._static_in = torch.zeros(image_shape, dtype=image_dtype, device=self.device)
        self._host_in = None
        self._host_copied = None
        self._slopes = torch.zeros(2 * self._num_pixels, dtype=torch.float32, device=self.device)
        self._ref = torch.zeros_like(self._slopes)
        self._ref_source = None

        def forward():
            return compute_slopes_pywfs_torch(
                self._static_in.reshape(-1),
                *self._indices,
                self._num_pixels,
                self._slopes,
                self._ref,
            )

        with torch.cuda.device(self.device):
            # Warm up on the side stream, as torch.cuda.graphs requires.
            self._stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(self._stream):
                for _ in range(self.WARMUP_ITERS):
                    forward()
            self._stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            # thread_local: other threads (soft-RTC components) may use CUDA
            # while this one captures.
            with torch.cuda.graph(graph, stream=self._stream, capture_error_mode="thread_local"):
                self._out = forward()
            # The graph freezes host-side control flow; check that it
            # reproduces the eager result exactly before trusting it.
            probe = (torch.rand(image_shape, device=self.device) * 1000.0).to(image_dtype)
            self._ref.copy_(torch.rand_like(self._ref))
            with torch.cuda.stream(self._stream):
                self._static_in.copy_(probe)
                graph.replay()
                replayed = self._out.clone()
                eager = forward()
            self._stream.synchronize()
            self._ref.zero_()
        if not torch.equal(replayed, eager):
            raise RuntimeError("the captured PYWFS graph does not reproduce the eager slopes")
        self._graph = graph

    def run(self, image, ref_slopes):
        """Queue the slopes of ``image`` (NumPy array or tensor); return the output tensor."""

        torch = self._torch
        current = torch.cuda.current_stream(self.device)
        with torch.cuda.device(self.device), torch.cuda.stream(self._stream):
            # Readers of the previous output (stream writes) go first.
            self._stream.wait_stream(current)
            if ref_slopes is not self._ref_source:
                self._ref.copy_(ref_slopes)
                self._ref_source = ref_slopes
            if isinstance(image, torch.Tensor):
                if image.is_cuda:
                    self._stream.wait_stream(torch.cuda.current_stream(image.device))
                self._static_in.copy_(image.reshape(self._static_in.shape), non_blocking=True)
            else:
                if self._host_in is None:
                    self._host_in = torch.empty(
                        self._static_in.shape, dtype=self._static_in.dtype, pin_memory=True
                    )
                elif self._host_copied is not None:
                    # The previous upload must be done before its pinned
                    # source is overwritten (normally it is: the caller
                    # synchronised on the previous result).
                    self._host_copied.synchronize()
                np.copyto(self._host_in.numpy(), np.asarray(image).reshape(self._static_in.shape))
                self._static_in.copy_(self._host_in, non_blocking=True)
                self._host_copied = self._stream.record_event()
            self._graph.replay()
        current.wait_stream(self._stream)
        return self._out


"""
Optimized for best performance.
Works very well with numba JIT compilation.
Performed better compared to a numpy only implementation
"""


@jit(nopython=True, nogil=True, cache=True, fastmath=True)
def _pywfs_slopes_from_pupils(
    p1: np.ndarray,
    p2: np.ndarray,
    p3: np.ndarray,
    p4: np.ndarray,
    tmp1: np.ndarray,
    tmp2: np.ndarray,
    num_pixels_in_pupils: int,
    pupil_count: int,
    slopes: np.ndarray,
    ref_slopes: np.ndarray,
):
    """Fill ``slopes`` from the four extracted pupil images (shared PYWFS tail).

    ``pupil_count`` is the number of pixels extracted into ``p1``; the flux
    normalization divides by it.
    """

    # Sum Pupils, Saving partial sums to avoid recomputing later
    total_sum = 0.0
    for i in range(num_pixels_in_pupils):  # Assuming all counts are equal
        tmp1[i] = p1[i] + p2[i]
        tmp2[i] = p3[i] + p4[i]
        total_sum += tmp1[i] + tmp2[i]
    if pupil_count == 0:
        for i in range(2 * num_pixels_in_pupils):
            slopes[i] = 0.0
        return slopes

    mean_value = total_sum / pupil_count
    if np.abs(mean_value) <= PYWFS_NORMALIZATION_EPS:
        for i in range(2 * num_pixels_in_pupils):
            slopes[i] = 0.0
        return slopes

    for i in range(num_pixels_in_pupils):
        # X slopes: pupils 1 + 2 against pupils 3 + 4
        slopes[i] = (tmp1[i] - tmp2[i]) / mean_value - ref_slopes[i]
        # Y slopes: pupils 1 + 3 against pupils 2 + 4
        slopes[num_pixels_in_pupils + i] = (
            (p1[i] + p3[i]) - (p2[i] + p4[i])
        ) / mean_value - ref_slopes[num_pixels_in_pupils + i]

    return slopes


@jit(nopython=True, nogil=True, cache=True, fastmath=True)
def compute_slopes_pywfs_optim_numba(
    image: np.ndarray,
    p1_mask: np.ndarray,
    p2_mask: np.ndarray,
    p3_mask: np.ndarray,
    p4_mask: np.ndarray,
    p1: np.ndarray,
    p2: np.ndarray,
    p3: np.ndarray,
    p4: np.ndarray,
    tmp1: np.ndarray,
    tmp2: np.ndarray,
    num_pixels_in_pupils: int,
    slopes: np.ndarray,
    ref_slopes: np.ndarray,
):
    """Compute pyramid-WFS slopes using a Numba-optimized CPU kernel.

    ``p*_mask`` are boolean masks over the flattened image.
    :func:`compute_slopes_pywfs_indexed_numba` gives the same result from
    pixel indices, about 3x faster; ``SlopesProcess`` uses that one.
    """

    # Mask Pupils out of image and convert to floats
    p1_count, p2_count, p3_count, p4_count = 0, 0, 0, 0
    for i in range(len(image)):
        if p1_mask[i]:
            p1[p1_count] = np.float32(image[i])
            p1_count += 1
        if p2_mask[i]:
            p2[p2_count] = np.float32(image[i])
            p2_count += 1
        if p3_mask[i]:
            p3[p3_count] = np.float32(image[i])
            p3_count += 1
        if p4_mask[i]:
            p4[p4_count] = np.float32(image[i])
            p4_count += 1

    return _pywfs_slopes_from_pupils(
        p1, p2, p3, p4, tmp1, tmp2, num_pixels_in_pupils, p1_count, slopes, ref_slopes
    )


@jit(nopython=True, nogil=True, cache=True, fastmath=True)
def compute_slopes_pywfs_indexed_numba(
    image: np.ndarray,
    p1_indices: np.ndarray,
    p2_indices: np.ndarray,
    p3_indices: np.ndarray,
    p4_indices: np.ndarray,
    p1: np.ndarray,
    p2: np.ndarray,
    p3: np.ndarray,
    p4: np.ndarray,
    tmp1: np.ndarray,
    tmp2: np.ndarray,
    num_pixels_in_pupils: int,
    slopes: np.ndarray,
    ref_slopes: np.ndarray,
):
    """Compute pyramid-WFS slopes from the pupils' flat pixel indices.

    Same result as :func:`compute_slopes_pywfs_optim_numba` with
    ``p*_indices = np.flatnonzero(p*_mask)``, but it visits only the pupil
    pixels instead of testing four masks at every pixel of the frame (about
    3x faster on a 240 x 240 frame). The four index arrays must have the
    same length, ``num_pixels_in_pupils``; nothing is bounds-checked.
    """

    for k in range(p1_indices.size):
        p1[k] = np.float32(image[p1_indices[k]])
        p2[k] = np.float32(image[p2_indices[k]])
        p3[k] = np.float32(image[p3_indices[k]])
        p4[k] = np.float32(image[p4_indices[k]])

    return _pywfs_slopes_from_pupils(
        p1, p2, p3, p4, tmp1, tmp2, num_pixels_in_pupils, p1_indices.size, slopes, ref_slopes
    )


"""
Optimized for best performance.
Works very well with numba JIT compilation.
Performed better compared to a numpy only implementation, while also
allowing for non-integer spacing.
"""


# Floating-point flags of the per-pixel SHWFS centroid kernels. "reassoc"
# lets LLVM split each sub-aperture sum over SIMD lanes and "contract" fuses
# multiply-adds; with a select in place of the threshold branch they halve
# the CoG kernel's time (see the CHANGELOG). Only the order of the additions
# changes: integer frames (the int32 ``wfs`` stream) give bit-identical
# slopes, since their sums are exact, and float frames agree to float32
# rounding. No "nnan"/"ninf": NaN pixels must still fail the threshold test.
# numba wants a ``set`` here, so each kernel gets its own copy.
_CENTROID_FASTMATH = ("reassoc", "contract")


@jit(nopython=True, nogil=True, cache=True, fastmath=set(_CENTROID_FASTMATH))
def compute_slopes_shwfs_optim_numba(
    image: np.ndarray,
    slopes: np.ndarray,
    unaberrated_slopes: np.ndarray,
    threshold: np.float32,
    spacing: np.float32,
    xvals: np.ndarray,
    offset_x: int,
    offset_y: int,
    int_n: int,
):
    """Compute Shack-Hartmann centroid slopes with a Numba kernel.

    The image is traversed lenslet by lenslet, thresholded locally, and reduced
    into x/y centroid offsets relative to the unaberrated reference slopes.

    Pixels are converted to float32 row by row as they are read, so the
    kernel only allocates two small scratch arrays and ``slopes`` can be
    reused across frames. Every entry of ``slopes`` is written: sub-apertures without
    flux above threshold, or falling outside the image, are set to 0.
    """

    # Compute the number of sub-apertures
    num_regions = unaberrated_slopes.shape[1]
    height, width = image.shape
    zero = np.float32(0)

    # Row m of xvals_t is column m of xvals, so the y weights of an image row
    # are contiguous like the x weights and the row loop vectorizes.
    xvals_t = np.empty((int_n, int_n), dtype=np.float32)
    for m in range(int_n):
        for n in range(int_n):
            xvals_t[m, n] = xvals[n, m]
    # Each image row is converted into this float32 buffer before it is
    # summed, so the (reassociated) sums compile to the same code for every
    # image dtype: a frame gives the same slopes as its float32 copy.
    row = np.empty(int_n, dtype=np.float32)

    # Loop over all regions
    for i in range(num_regions):
        start_i = int(round(spacing * i)) + offset_y
        for j in range(num_regions):
            start_j = int(round(spacing * j)) + offset_x

            # Sub-apertures without flux (or outside the image) read 0
            slopes[i, j] = 0.0
            slopes[i + num_regions, j] = 0.0

            # Ensure we stay within the bounds of the image
            if start_i < 0 or start_j < 0 or start_j + int_n > width or start_i + int_n > height:
                continue

            norm = zero
            weight_x = zero
            weight_y = zero
            for m in range(int_n):
                pixels = image[start_i + m, start_j : start_j + int_n]
                for n in range(int_n):
                    value = np.float32(pixels[n])
                    # Pixels at or below threshold add 0. A select instead of
                    # a branch: background pixels sit near the threshold, so
                    # a branch mispredicts often and blocks vectorization.
                    row[n] = value if value > threshold else zero
                x_weights = xvals[m]
                y_weights = xvals_t[m]
                for n in range(int_n):
                    value = row[n]
                    norm += value
                    weight_x += x_weights[n] * value
                    weight_y += y_weights[n] * value

            # If we have flux in the sub aperture
            if norm > 0:
                # Normalize the centroids and remove the reference slope
                slopes[i, j] = weight_x / norm - unaberrated_slopes[i, j]
                slopes[i + num_regions, j] = (
                    weight_y / norm - unaberrated_slopes[i + num_regions, j]
                )

    return slopes


SHWFS_CENTROIDERS = ("cog", "wcog", "correlation")
FWHM_PER_SIGMA = float(2.0 * np.sqrt(2.0 * np.log(2.0)))


def shwfs_subaperture_coords(int_n: int) -> np.ndarray:
    """Return the 1D pixel coordinates used by every SHWFS centroider.

    Pixel ``k`` of a sub-aperture sits at ``k - (int_n - 1) / 2``, the pixel
    centre convention of aocore CONVENTIONS 1.2: a spot on the optical axis
    of the sub-aperture reads 0, also between the two middle pixels of an
    even-sized one (#163). The ``xvals`` grid of the thresholded CoG kernel
    uses the same coordinates, so all centroiders report spot positions in
    the same frame.
    """

    int_n = int(int_n)
    return (np.arange(int_n) - (int_n - 1) / 2.0).astype(np.float32)


def wcog_gain_correction(weight_fwhm: float, spot_fwhm: float) -> float:
    """Return the factor that undoes the WCoG gain loss for a Gaussian spot.

    For a Gaussian spot of standard deviation ``s`` weighted by a Gaussian of
    standard deviation ``w`` centred on the reference, the weighted CoG
    measures ``w**2 / (w**2 + s**2)`` of the true displacement. The inverse,
    ``1 + (spot_fwhm / weight_fwhm) ** 2``, is exact only for Gaussian spots
    close to the weight centre; returns ``1.0`` when ``spot_fwhm <= 0``.
    """

    if spot_fwhm <= 0:
        return 1.0
    if weight_fwhm <= 0:
        raise ValueError("weight_fwhm must be > 0")
    return float(1.0 + (float(spot_fwhm) / float(weight_fwhm)) ** 2)


@jit(nopython=True, nogil=True, cache=True)
def build_shwfs_wcog_weights_numba(
    coords: np.ndarray,
    weight_centers: np.ndarray,
    inv_two_sigma2: np.float32,
    weights_x: np.ndarray,
    weights_y: np.ndarray,
):
    """Fill the separable WCoG Gaussian weights of every sub-aperture.

    ``weights_x[i, j, n]`` and ``weights_y[i, j, m]`` receive
    ``exp(-(coords - c)**2 * inv_two_sigma2)`` for the weight centre ``c`` of
    sub-aperture ``(i, j)`` (x in ``weight_centers[:N]``, y in
    ``weight_centers[N:]``). The weights only change with the centres or the
    FWHM, so they are built once rather than per frame.
    """

    num_regions = weights_x.shape[0]
    for i in range(num_regions):
        for j in range(num_regions):
            cx = weight_centers[i, j]
            cy = weight_centers[i + num_regions, j]
            for k in range(coords.shape[0]):
                dx = coords[k] - cx
                dy = coords[k] - cy
                weights_x[i, j, k] = np.exp(-dx * dx * inv_two_sigma2)
                weights_y[i, j, k] = np.exp(-dy * dy * inv_two_sigma2)
    return weights_x, weights_y


@jit(nopython=True, nogil=True, cache=True, fastmath=set(_CENTROID_FASTMATH))
def compute_slopes_shwfs_wcog_numba(
    image: np.ndarray,
    slopes: np.ndarray,
    unaberrated_slopes: np.ndarray,
    threshold: np.float32,
    spacing: np.float32,
    coords: np.ndarray,
    offset_x: int,
    offset_y: int,
    int_n: int,
    weight_centers: np.ndarray,
    weights_x: np.ndarray,
    weights_y: np.ndarray,
    gain: np.float32,
):
    """Compute Shack-Hartmann slopes with a Gaussian-weighted CoG.

    Pixels above ``threshold`` are multiplied by the separable Gaussian
    weights ``weights_x[i, j] x weights_y[i, j]`` (see
    :func:`build_shwfs_wcog_weights_numba`) centred on ``weight_centers``
    (pixel offsets in the ``coords`` frame, x in rows ``[:N]`` and y in rows
    ``[N:]``). The displacement from the weight centre is multiplied by
    ``gain`` (``1`` leaves the WCoG gain loss uncorrected, see
    :func:`wcog_gain_correction`) and added back to the centre, so the result
    is a spot position in the same frame as the thresholded CoG. The
    reference ``unaberrated_slopes`` are then subtracted.

    Every entry of ``slopes`` is written: sub-apertures without flux above
    threshold, or falling outside the image, are set to 0.
    """

    num_regions = unaberrated_slopes.shape[1]
    height, width = image.shape
    zero = np.float32(0)
    # float32 copy of one image row (see compute_slopes_shwfs_optim_numba).
    row = np.empty(int_n, dtype=np.float32)
    for i in range(num_regions):
        start_i = int(round(spacing * i)) + offset_y
        for j in range(num_regions):
            start_j = int(round(spacing * j)) + offset_x
            slopes[i, j] = 0.0
            slopes[i + num_regions, j] = 0.0
            if start_i < 0 or start_j < 0 or start_j + int_n > width or start_i + int_n > height:
                continue

            cx = weight_centers[i, j]
            cy = weight_centers[i + num_regions, j]
            x_weights = weights_x[i, j]
            norm = 0.0
            sum_x = 0.0
            sum_y = 0.0
            for m in range(int_n):
                pixels = image[start_i + m, start_j : start_j + int_n]
                for n in range(int_n):
                    value = np.float32(pixels[n])
                    # Select, not branch (see compute_slopes_shwfs_optim_numba).
                    row[n] = value if value > threshold else zero
                row_norm = 0.0
                row_x = 0.0
                for n in range(int_n):
                    value = row[n]
                    weighted = value * x_weights[n]
                    row_norm += weighted
                    row_x += weighted * coords[n]
                row_weight = weights_y[i, j, m]
                norm += row_weight * row_norm
                sum_x += row_weight * row_x
                sum_y += row_weight * row_norm * coords[m]

            if norm > 0:
                slopes[i, j] = cx + gain * (sum_x / norm - cx) - unaberrated_slopes[i, j]
                slopes[i + num_regions, j] = (
                    cy + gain * (sum_y / norm - cy) - unaberrated_slopes[i + num_regions, j]
                )

    return slopes


@jit(nopython=True, nogil=True, cache=True)
def build_shwfs_correlation_templates_numba(
    reference_image: np.ndarray,
    threshold: np.float32,
    spacing: np.float32,
    offset_x: int,
    offset_y: int,
    int_n: int,
    search_radius: int,
    templates: np.ndarray,
    template_flux: np.ndarray,
):
    """Fill the per-sub-aperture correlation templates from a reference frame.

    ``templates[i, j]`` receives the thresholded central
    ``int_n - 2 * search_radius`` square of sub-aperture ``(i, j)`` and
    ``template_flux[i, j]`` the thresholded flux of the whole sub-aperture
    (0 for sub-apertures without flux or outside the image).
    """

    num_regions = template_flux.shape[0]
    core = int_n - 2 * search_radius
    for i in range(num_regions):
        for j in range(num_regions):
            start_i = int(round(spacing * i)) + offset_y
            start_j = int(round(spacing * j)) + offset_x
            template_flux[i, j] = 0.0
            for a in range(core):
                for b in range(core):
                    templates[i, j, a, b] = 0.0
            if (
                start_i < 0
                or start_j < 0
                or start_j + int_n > reference_image.shape[1]
                or start_i + int_n > reference_image.shape[0]
            ):
                continue
            flux = 0.0
            for m in range(int_n):
                for n in range(int_n):
                    value = np.float32(reference_image[start_i + m, start_j + n])
                    if value > threshold:
                        flux += value
                        a = m - search_radius
                        b = n - search_radius
                        if 0 <= a < core and 0 <= b < core:
                            templates[i, j, a, b] = value
            template_flux[i, j] = flux
    return templates, template_flux


@jit(nopython=True, nogil=True, cache=True)
def _subpixel_minimum_3x3(scores, best_i, best_j, num_shifts):
    """Return the sub-pixel ``(dx, dy)`` offset of a score minimum.

    Uses the 2D quadratic interpolation (2QI) of Löfdahl (2010, A&A 524,
    A90) over the 3x3 neighbourhood, which unlike two 1D parabolas accounts
    for the cross term of non-separable (extended) scenes. On the edge of the
    search window, or when the quadratic has no minimum, it falls back to a
    three-point parabola along each axis that has both neighbours, and to 0
    otherwise. Offsets are clamped to +/- 1 pixel.
    """

    s0 = scores[best_i, best_j]
    has_x = 0 < best_j < num_shifts - 1
    has_y = 0 < best_i < num_shifts - 1
    if has_x and has_y:
        a2 = 0.5 * (scores[best_i, best_j + 1] - scores[best_i, best_j - 1])
        a3 = 0.5 * (scores[best_i, best_j + 1] - 2.0 * s0 + scores[best_i, best_j - 1])
        a4 = 0.5 * (scores[best_i + 1, best_j] - scores[best_i - 1, best_j])
        a5 = 0.5 * (scores[best_i + 1, best_j] - 2.0 * s0 + scores[best_i - 1, best_j])
        a6 = 0.25 * (
            scores[best_i + 1, best_j + 1]
            - scores[best_i + 1, best_j - 1]
            - scores[best_i - 1, best_j + 1]
            + scores[best_i - 1, best_j - 1]
        )
        det = a6 * a6 - 4.0 * a3 * a5
        if a3 > 0 and a5 > 0 and det < 0:
            dx = (2.0 * a2 * a5 - a4 * a6) / det
            dy = (2.0 * a3 * a4 - a2 * a6) / det
            return min(1.0, max(-1.0, dx)), min(1.0, max(-1.0, dy))
    dx = 0.0
    dy = 0.0
    if has_x:
        left = scores[best_i, best_j - 1]
        right = scores[best_i, best_j + 1]
        denom = left - 2.0 * s0 + right
        if denom > 0:
            dx = min(1.0, max(-1.0, 0.5 * (left - right) / denom))
    if has_y:
        up = scores[best_i - 1, best_j]
        down = scores[best_i + 1, best_j]
        denom = up - 2.0 * s0 + down
        if denom > 0:
            dy = min(1.0, max(-1.0, 0.5 * (up - down) / denom))
    return dx, dy


@jit(nopython=True, nogil=True, cache=True, fastmath=True)
def _shwfs_correlation_row_numba(
    i: int,
    image: np.ndarray,
    slopes: np.ndarray,
    unaberrated_slopes: np.ndarray,
    threshold: np.float32,
    spacing: np.float32,
    offset_x: int,
    offset_y: int,
    int_n: int,
    templates: np.ndarray,
    template_flux: np.ndarray,
    ref_positions: np.ndarray,
    search_radius: int,
    window: np.ndarray,
    scores: np.ndarray,
):
    """Slopes of sub-aperture row ``i``; see :func:`compute_slopes_shwfs_correlation_numba`."""

    num_regions = unaberrated_slopes.shape[1]
    num_shifts = 2 * search_radius + 1
    core = int_n - 2 * search_radius
    for j in range(num_regions):
        start_i = int(round(spacing * i)) + offset_y
        start_j = int(round(spacing * j)) + offset_x
        slopes[i, j] = 0.0
        slopes[i + num_regions, j] = 0.0
        if (
            start_i < 0
            or start_j < 0
            or start_j + int_n > image.shape[1]
            or start_i + int_n > image.shape[0]
        ):
            continue
        ref_flux = template_flux[i, j]
        if ref_flux <= 0:
            continue

        flux = 0.0
        for m in range(int_n):
            for n in range(int_n):
                value = np.float32(image[start_i + m, start_j + n])
                if value > threshold:
                    window[m, n] = value
                    flux += value
                else:
                    window[m, n] = 0.0
        if flux <= 0:
            continue
        scale = np.float32(ref_flux / flux)
        for m in range(int_n):
            for n in range(int_n):
                window[m, n] *= scale

        template = templates[i, j]
        best = np.inf
        best_i = search_radius
        best_j = search_radius
        for di in range(num_shifts):
            for dj in range(num_shifts):
                score = np.float32(0.0)
                for a in range(core):
                    row = window[di + a]
                    template_row = template[a]
                    for b in range(core):
                        diff = row[dj + b] - template_row[b]
                        score += diff * diff
                scores[di, dj] = score
                if score < best:
                    best = score
                    best_i = di
                    best_j = dj

        shift_x, shift_y = _subpixel_minimum_3x3(scores, best_i, best_j, num_shifts)
        shift_x += best_j - search_radius
        shift_y += best_i - search_radius

        slopes[i, j] = ref_positions[i, j] + shift_x - unaberrated_slopes[i, j]
        slopes[i + num_regions, j] = (
            ref_positions[i + num_regions, j] + shift_y - unaberrated_slopes[i + num_regions, j]
        )


@jit(nopython=True, nogil=True, cache=True, fastmath=True)
def compute_slopes_shwfs_correlation_numba(
    image: np.ndarray,
    slopes: np.ndarray,
    unaberrated_slopes: np.ndarray,
    threshold: np.float32,
    spacing: np.float32,
    offset_x: int,
    offset_y: int,
    int_n: int,
    templates: np.ndarray,
    template_flux: np.ndarray,
    ref_positions: np.ndarray,
    search_radius: int,
    window: np.ndarray,
    scores: np.ndarray,
):
    """Compute Shack-Hartmann slopes by correlating against reference templates.

    For each sub-aperture the thresholded live image is flux-normalised to the
    template's flux, and the squared-difference function between the
    template (the central ``int_n - 2 * search_radius`` square of the
    reference, see :func:`build_shwfs_correlation_templates_numba`) and the
    live image is evaluated for every integer shift within
    ``+/- search_radius`` pixels. The template always overlaps the live
    window fully, so there is no overlap bias. The minimum is refined to
    sub-pixel precision with a three-point parabola along each axis; a
    minimum on the edge of the search window is not refined (the shift is
    clamped to the window).

    The measured shift is added to ``ref_positions`` (the thresholded CoG of
    the reference frame) so the result is a spot position in the same frame
    as the CoG centroiders, and ``unaberrated_slopes`` is subtracted.

    ``window`` (``int_n x int_n``) and ``scores``
    (``(2R+1) x (2R+1)``) are float scratch buffers. Every entry of
    ``slopes`` is written: sub-apertures without flux above threshold (live or
    reference), or outside the image, are set to 0.
    """

    for i in range(unaberrated_slopes.shape[1]):
        _shwfs_correlation_row_numba(
            i,
            image,
            slopes,
            unaberrated_slopes,
            threshold,
            spacing,
            offset_x,
            offset_y,
            int_n,
            templates,
            template_flux,
            ref_positions,
            search_radius,
            window,
            scores,
        )
    return slopes


@jit(nopython=True, nogil=True, cache=True, fastmath=True, parallel=True)
def compute_slopes_shwfs_correlation_parallel_numba(
    image: np.ndarray,
    slopes: np.ndarray,
    unaberrated_slopes: np.ndarray,
    threshold: np.float32,
    spacing: np.float32,
    offset_x: int,
    offset_y: int,
    int_n: int,
    templates: np.ndarray,
    template_flux: np.ndarray,
    ref_positions: np.ndarray,
    search_radius: int,
    windows: np.ndarray,
    row_scores: np.ndarray,
):
    """Multi-threaded :func:`compute_slopes_shwfs_correlation_numba`, same result.

    Splits the sub-aperture rows over ``numba.get_num_threads()`` threads.
    ``windows`` and ``row_scores`` hold one scratch buffer per row. Call it only
    with a thread-safe numba threading layer (:func:`threadsafe_numba_layer`):
    the WFS thread may run a parallel kernel at the same time.
    """

    for i in prange(unaberrated_slopes.shape[1]):
        _shwfs_correlation_row_numba(
            i,
            image,
            slopes,
            unaberrated_slopes,
            threshold,
            spacing,
            offset_x,
            offset_y,
            int_n,
            templates,
            template_flux,
            ref_positions,
            search_radius,
            windows[i],
            row_scores[i],
        )
    return slopes


def threadsafe_numba_layer() -> str | None:
    """Return numba's threading layer if several threads may use it at once.

    numba picks one layer per process at the first parallel call. With its
    fallback, ``workqueue``, two threads that run parallel kernels at the same
    time crash the process; ``omp`` and ``tbb`` are safe. This starts the layer,
    asking for a safe one unless ``NUMBA_THREADING_LAYER`` names one, and returns
    ``None`` when none is available.
    """

    configured = numba.config.THREADING_LAYER
    if configured == "default":
        numba.config.THREADING_LAYER = "threadsafe"
    try:
        numba.get_num_threads()  # starts the layer
        layer = numba.threading_layer()
    except ValueError:
        return None  # no safe layer; the restored setting still allows workqueue
    finally:
        numba.config.THREADING_LAYER = configured
    return layer if layer in ("omp", "tbb") else None


def parse_pupil_location(location) -> tuple[int, int]:
    """Parse a PYWFS ``pupils`` entry ``"x,y"`` into ``(x, y)`` = (column, row).

    pyrtc 1.x parsed the string as ``row,column`` of its ``(width, height)``
    stream; see the migration notes for configs written for adapters that
    did not transpose frames.
    """

    if isinstance(location, str):
        parts = location.split(",")
    else:
        parts = list(location)
    if len(parts) != 2:
        raise ValueError(f"slopes: pupil location {location!r} is not 'x,y'")
    return int(parts[0]), int(parts[1])


def default_pupil_layout(image_shape) -> tuple[list[tuple[int, int]], int]:
    """Return the default PYWFS ``(pupil_locs, radius)`` for a ``(height, width)`` image.

    The pupils sit at the quadrant centres, ordered (low x, low y), (low x,
    high y), (high x, low y), (high x, high y), so that the x slope compares
    columns.
    """

    height, width = (int(axis) for axis in image_shape)
    x0, x1 = int(0.25 * width), int(0.75 * width)
    y0, y1 = int(0.25 * height), int(0.75 * height)
    radius = min(height - y1, width - x1)
    return [(x0, y0), (x0, y1), (x1, y0), (x1, y1)], radius


class SlopesProcess(Component):
    """
    A class to handle real-time slope computation for wavefront sensors.

    Config
    ------
    type : str
        Type of the WFS ("PYWFS" or "SHWFS", case-insensitive).
    signal_type : str
        Type of signal. Only "slopes" (case-insensitive) is supported; any
        other value raises ``ValueError`` at construction.
    image_noise : float, optional
        Image noise. Default is 0.0.
    central_obscuration_ratio : float, optional
        Central obscuration ratio. Default is 0.0.
    flat_norm : float, optional
        Normalization factor for the flat. Required for "PYWFS" with "slopes" signal_type.
    pupils : list of str, optional
        Pupil centres as ``"x,y"`` strings: x is the column and y the row of
        the ``wfs`` image (``[y, x]``, #162). List them as (low x, low y),
        (low x, high y), (high x, low y), (high x, high y), so that the x
        slope compares the pupils across columns: ``sx = (p1 + p2) - (p3 +
        p4)`` and ``sy = (p1 + p3) - (p2 + p4)``. Default: the four quadrant
        centres in that order.
    pupils_radius : int, optional
        Radius of the pupils. Required for "PYWFS".
    contrast : float, optional
        Contrast for "SHWFS". Default is 0. Pixels at or below
        ``image_noise * contrast`` are ignored by every centroider.
    centroider : str, optional
        SHWFS centroiding algorithm: ``"cog"`` (thresholded centre of
        gravity, default), ``"wcog"`` (Gaussian-weighted CoG) or
        ``"correlation"`` (correlation against a reference image).
    wcog_fwhm : float, optional
        FWHM in pixels of the WCoG Gaussian weight. Default is half the
        sub-aperture size.
    wcog_spot_fwhm : float, optional
        Spot FWHM in pixels used to correct the WCoG gain loss. Default is 0
        (no correction; the interaction matrix absorbs the gain).
    correlation_search_radius : int, optional
        Correlation search half-width in pixels. Default is a quarter of the
        sub-aperture size (at least 1).
    num_threads : int, optional
        Threads for the ``"correlation"`` centroider. Default is 1. Needs numba's
        ``omp`` or ``tbb`` threading layer.
    reference_image_file : str, optional
        File holding the SHWFS reference image used by ``"correlation"``
        (templates) and ``"wcog"`` (weight centres). Default is "".
    sub_ap_spacing : float, optional
        Sub-aperture spacing for "SHWFS".
    sub_ap_offset_x : float, optional
        Sub-aperture offset in X direction for "SHWFS".
    sub_ap_offset_y : float, optional
        Sub-aperture offset in Y direction for "SHWFS".
    ref_slope_count : int, optional
        Number of reference slopes for averaging. Default is 1000.
    valid_sub_aps_file : str, optional
        File containing valid sub-aperture mask. Default is "".
    ref_slopes_file : str, optional
        File containing reference slopes. Default is "".
    legacy_calibration : str, optional
        How to read pyrtc 1.x calibration files (valid sub-apertures,
        reference slopes, reference image): ``"yx"``, ``"xy"`` or ``"as_is"``
        (see :mod:`pyrtc.calibration`). Unset, 1.x files are refused.

    Slopes are in pixels with x along the image columns and y along the
    rows, in the blocked layout ``[sx..., sy...]`` (aocore CONVENTIONS 7.1).
    SHWFS sub-apertures are ordered row-major over ``(subap_y, subap_x)``,
    and ``signal_2d`` stacks the ``N x N`` x-slope map on the y-slope map.

    Attributes
    ----------
    conf_wfs : dict
        Wavefront sensor configuration.
    name : str
        Name of the process.
    image_shape : tuple
        Shape of the WFS image.
    conf : dict
        Slopes configuration.
    wfs_meta : numpy.ndarray
        Metadata of the WFS image.
    image_dtype : type
        Data type of the WFS image.
    wfs_shm : pyshmem.SharedMemory
        Shared memory object for the WFS image.
    signal_dtype : type
        Data type of the signal.
    image_noise : float
        Image noise.
    central_obscuration_ratio : float
        Central obscuration ratio.
    wfs_type : str
        Type of the WFS.
    signal_type : str
        Type of signal.
    valid_sub_aps : numpy.ndarray or None
        Valid sub-aperture mask.
    shwfs_contrast : float
        Contrast for "SHWFS".
    centroider : str
        SHWFS centroiding algorithm.
    reference_image : numpy.ndarray or None
        SHWFS reference image for the ``"wcog"`` and ``"correlation"``
        centroiders.
    sub_ap_spacing : float
        Sub-aperture spacing for "SHWFS".
    num_regions : int
        Number of regions for "SHWFS".
    offset_x : float
        Sub-aperture offset in X direction for "SHWFS".
    offset_y : float
        Sub-aperture offset in Y direction for "SHWFS".
    ref_slope_count : int
        Number of reference slopes for averaging.
    signal_2d_size : int
        Size of the 2D signal.
    signal_2d_shape : tuple
        Shape of the 2D signal.
    valid_sub_aps_file : str
        File containing valid sub-aperture mask.
    signal_size : int
        Size of the signal.
    signal_shape : tuple
        Shape of the signal.
    signal : pyshmem.SharedMemory
        Shared memory object for the signal.
    signal_2d : pyshmem.SharedMemory
        Shared memory object for the 2D signal.
    ref_slopes_file : str
        File containing reference slopes.
    ref_slopes : numpy.ndarray
        Reference slopes.
    gpu_device : str
        Default device if using GPU
    flat_norm : float
        Normalization factor for the flat.
    pupil_locs : list of tuple
        List of pupil locations.
    pupil_radius : int
        Radius of the pupils.
    pupil_mask : numpy.ndarray
        Mask of the pupils.
    p1mask : numpy.ndarray
        Mask for pupil 1.
    p2mask : numpy.ndarray
        Mask for pupil 2.
    p3mask : numpy.ndarray
        Mask for pupil 3.
    p4mask : numpy.ndarray
        Mask for pupil 4.
    """

    SUPPORTED_WFS_TYPES = ("SHWFS", "PYWFS")
    SUPPORTED_SIGNAL_TYPES = ("slopes",)

    @property
    def _signal_lock(self) -> threading.RLock:
        """Lock serializing frame processing against geometry/reference changes.

        ``compute_signal`` holds it while it computes and publishes one frame
        (not while it waits for the WFS image), and ``set_pupils`` /
        ``set_ref_slopes`` hold it while they swap buffers and streams, so the
        worker never sees a half-updated configuration. Created on first use
        so instances built with ``__new__`` (tests) work too.
        """

        lock = self.__dict__.get("_signal_lock_obj")
        if lock is None:
            lock = self.__dict__.setdefault("_signal_lock_obj", threading.RLock())
        return lock

    @classmethod
    def normalize_signal_types(cls, conf) -> tuple[str, str]:
        """Return the lower-cased ``(type, signal_type)`` of a slopes config.

        Raises ``ValueError`` for missing or unsupported values, so a bad
        config fails at construction instead of leaving ``compute_signal``
        silently publishing nothing.
        """

        normalized = []
        for key, supported in (
            ("type", cls.SUPPORTED_WFS_TYPES),
            ("signal_type", cls.SUPPORTED_SIGNAL_TYPES),
        ):
            value = conf.get(key) if hasattr(conf, "get") else None
            lowered = value.strip().lower() if isinstance(value, str) else None
            if lowered not in {choice.lower() for choice in supported}:
                raise ValueError(
                    f"slopes: unsupported {key} {value!r}; supported values are "
                    f"{', '.join(supported)} (case-insensitive)"
                )
            normalized.append(lowered)
        return normalized[0], normalized[1]

    def __init__(self, conf) -> None:
        try:
            # Validate before Component.__init__ starts the worker threads.
            wfs_type, signal_type = self.normalize_signal_types(conf)
            super().__init__(conf)
            self.conf = conf
            self.name = "Slopes"

            self.wfs_shm = open_stream(self.input_stream_name("wfs"), gpu_device=self.gpu_device)
            self.image_shape = tuple(self.wfs_shm.shape)
            self.image_dtype = np.dtype(self.wfs_shm.dtype)
            # Pre-allocated hot-path read buffer (ignored for GPU streams).
            self._image_buffer = np.empty(self.image_shape, dtype=self.image_dtype)
            self.register_input_stream("wfs", self.wfs_shm)

            self.signal_dtype = np.float32
            self.image_noise = set_from_config(self.conf, "image_noise", 0.0)
            self.central_obscuration_ratio = set_from_config(
                self.conf, "central_obscuration_ratio", 0.0
            )

            self.wfs_type = wfs_type
            self.signal_type = signal_type
            self.valid_sub_aps = None
            self.valid_sub_aps_file = set_from_config(self.conf, "valid_sub_aps_file", "")

            self.ref_slopes_file = set_from_config(self.conf, "ref_slopes_file", "")
            self.ref_slope_count = set_from_config(self.conf, "ref_slope_count", 1000)
            self.legacy_calibration = normalize_legacy_calibration(
                set_from_config(self.conf, "legacy_calibration", None)
            )

            if self.wfs_type == "pywfs":
                if "pupils" in self.conf.keys():
                    self.set_pupils(
                        [parse_pupil_location(loc) for loc in self.conf["pupils"]],
                        self.conf["pupils_radius"],
                    )
                else:
                    self.set_pupils(*default_pupil_layout(self.image_shape))
                if self.signal_type == "slopes":
                    self.flat_norm = set_from_config(self.conf, "flat_norm", True)
                # set_pupils allocated the PYWFS work buffers and reference slopes.

            elif self.wfs_type == "shwfs":
                self.shwfs_contrast = set_from_config(self.conf, "contrast", 0.0)
                self.sub_ap_spacing = self.conf["sub_ap_spacing"]
                self.region_size, self.num_regions = shwfs_geometry(
                    self.image_shape, self.sub_ap_spacing
                )
                self.offset_x = self.conf["sub_ap_offset_x"]
                self.offset_y = self.conf["sub_ap_offset_y"]
                # xvals[m, n] is the x (column) coordinate of pixel (m, n).
                coords = shwfs_subaperture_coords(self.region_size)
                self.xvals = np.meshgrid(coords, coords)[0].astype(self.signal_dtype)

                self.signal_2d_size = int(2 * self.num_regions**2)
                self.signal_2d_shape = (2 * self.num_regions, self.num_regions)

                self.valid_sub_aps = np.ones(self.signal_2d_shape, dtype=bool)
                self.load_valid_sub_aps()

                self.signal_size = np.sum(self.valid_sub_aps)
                self.signal_shape = (self.signal_size,)

                logger.info(
                    "SHWFS slopes configured sub_ap_spacing=%s num_regions=%s offset_x=%s offset_y=%s signal_size=%s signal_shape=%s signal_dtype=%s",
                    self.sub_ap_spacing,
                    self.num_regions,
                    self.offset_x,
                    self.offset_y,
                    self.signal_size,
                    self.signal_shape,
                    self.signal_dtype,
                )

                self._configure_signal_streams(self.signal_shape, self.signal_2d_shape)

                self.ref_slopes = np.zeros(self.signal_2d_shape, dtype=self.signal_dtype)
                self._configure_shwfs_centroider()

            self.load_ref_slopes()
            self.warmup()
            self.logger.info(
                "Initialized slopes process wfs_type=%s signal_type=%s image_shape=%s",
                self.wfs_type,
                self.signal_type,
                self.image_shape,
            )
        except Exception:
            logger.exception("Failed to initialize slopes process")
            raise

    def _close_signal_streams(self) -> None:
        """Close any currently attached signal output streams."""

        for attribute_name in ("signal", "signal_2d"):
            stream = getattr(self, attribute_name, None)
            if stream is None or not hasattr(stream, "close"):
                continue
            try:
                stream.close()
            except Exception:
                logger.debug(
                    "Failed closing %s stream during rebuild", attribute_name, exc_info=True
                )

    def _existing_output_stream_matches(
        self, stream_name: str, expected_shape: tuple[int, ...]
    ) -> bool:
        """Return ``True`` when an existing SHM matches the expected output shape."""

        try:
            stream = open_stream(self.output_stream_name(stream_name), gpu_device=self.gpu_device)
        except Exception:
            return False

        try:
            return tuple(stream.shape) == tuple(expected_shape) and np.dtype(
                stream.dtype
            ) == np.dtype(self.signal_dtype)
        finally:
            try:
                stream.close()
            except Exception:
                logger.debug(
                    "Failed closing temporary stream probe for %s", stream_name, exc_info=True
                )

    def _configure_signal_streams(
        self,
        signal_shape: tuple[int, ...],
        signal2d_shape: tuple[int, ...],
        *,
        rebuild: bool = False,
    ) -> None:
        """Create or rebuild the signal and signal_2d output streams.

        Parameters
        ----------
        signal_shape : tuple of int
            Desired one-dimensional signal shape.
        signal2d_shape : tuple of int
            Desired two-dimensional display shape.
        rebuild : bool, optional
            When ``True`` force a rebuild of the underlying SHMs. This is used
            when pupil geometry changes can resize the signal outputs.
        """

        self.signal_shape = tuple(int(axis) for axis in signal_shape)
        self.signal_2d_shape = tuple(int(axis) for axis in signal2d_shape)

        needs_rebuild = rebuild
        if not needs_rebuild:
            needs_rebuild = not self._existing_output_stream_matches("signal", self.signal_shape)
        if not needs_rebuild:
            needs_rebuild = not self._existing_output_stream_matches(
                "signal_2d", self.signal_2d_shape
            )

        if needs_rebuild:
            self._close_signal_streams()
            clear_shms([self.output_stream_name("signal"), self.output_stream_name("signal_2d")])

        self.signal = create_stream(
            self.output_stream_name("signal"),
            self.signal_shape,
            self.signal_dtype,
            gpu_device=self.gpu_device,
        )
        self.signal_2d = create_stream(
            self.output_stream_name("signal_2d"),
            self.signal_2d_shape,
            self.signal_dtype,
            gpu_device=self.gpu_device,
        )
        self.register_output_stream("signal", self.signal)
        self.register_output_stream("signal_2d", self.signal_2d)

    def read(self, block=True):
        """
        Read the current signal.

        Returns
        -------
        numpy.ndarray
            Current signal.
        """
        if block:
            return self.read_stream("signal")
        return self.read_stream("signal", block=False)

    def read_image(self, block=True):
        """
        Read the current WFS image.

        Returns
        -------
        numpy.ndarray
            Current WFS image.
        """
        if block:
            return self.read_stream("wfs")
        return self.read_stream("wfs", block=False)

    def set_valid_sub_aps(self, valid_sub_aps):
        """
        Set the valid sub-aperture mask. Converts to boolean if not already

        On a built SHWFS component, a mask with another number of valid slopes
        changes the length of ``signal``, so both output streams are created
        again. Components that read them, such as the loop, must then be built
        again. Any change of the mask needs a new interaction matrix.

        Parameters
        ----------
        valid_sub_aps : numpy.ndarray
            Valid sub-aperture mask.
        """
        component_logger = getattr(self, "logger", logger)
        try:
            valid_sub_aps = np.asarray(valid_sub_aps)
            # Without a signal stream the component is still being built.
            live = self.wfs_type == "shwfs" and "signal" in self._stream_outputs
            if self.wfs_type == "shwfs":
                expected = tuple(np.shape(self.valid_sub_aps))
                if valid_sub_aps.shape != expected:
                    raise ValueError(
                        f"valid_sub_aps has shape {valid_sub_aps.shape}; this SHWFS geometry "
                        f"needs {expected}"
                    )
                if not valid_sub_aps.any():
                    raise ValueError("valid_sub_aps leaves no valid sub-aperture")
            with self._signal_lock:
                if live and not np.array_equal(self.valid_sub_aps, valid_sub_aps.astype(bool)):
                    size = int(np.count_nonzero(valid_sub_aps))
                    if (size,) != tuple(self.signal_shape):
                        component_logger.warning(
                            "The signal length changes from %s to %s; build the components "
                            "that read it (the loop) again and take a new interaction matrix",
                            self.signal_shape[0],
                            size,
                        )
                        self._configure_signal_streams((size,), self.signal_2d_shape, rebuild=True)
                        self.signal_size = size
                    else:
                        component_logger.warning(
                            "The valid sub-apertures changed; take a new interaction matrix"
                        )
                self.valid_sub_aps = valid_sub_aps.astype(bool)
                # In the stream's dtype, so publishing it needs no conversion.
                self.cur_signal_2d = np.zeros(
                    valid_sub_aps.shape, dtype=getattr(self, "signal_dtype", np.float32)
                )
            component_logger.info("Set valid sub-aperture mask shape=%s", valid_sub_aps.shape)
        except Exception:
            component_logger.exception("Failed to set valid sub-aperture mask")
            raise
        return

    def take_valid_sub_aps(self, flux_fraction=0.5, count=None, timeout=30.0):
        """
        Measure the valid SHWFS sub-apertures from the flux they receive.

        Averages the next WFS frames, sums the pixels above the centroiding
        threshold in each sub-aperture, and keeps the sub-apertures with at
        least ``flux_fraction`` of the flux of the brightest one. The mask is
        set with :meth:`set_valid_sub_aps`, so the loop must be built and
        calibrated afterwards. Store it with :meth:`save_valid_sub_aps`.

        The frames must be dark-subtracted: a background adds the same flux to
        every sub-aperture.

        Parameters
        ----------
        flux_fraction : float, optional
            Smallest flux to keep, as a fraction (0 to 1) of the brightest
            sub-aperture. Default is 0.5.
        count : int, optional
            Number of frames to average. Defaults to ``ref_slope_count``.
        timeout : float, optional
            Longest wait for each frame, in seconds, before ``TimeoutError``.
            ``None`` waits forever. Default is 30.

        Returns
        -------
        numpy.ndarray
            The new mask, with the shape of ``signal_2d``.
        """
        if self.wfs_type != "shwfs":
            raise ValueError("take_valid_sub_aps needs an SHWFS; PYWFS masks come from the pupils")
        if not 0 < flux_fraction <= 1:
            raise ValueError(f"flux_fraction must be in (0, 1], got {flux_fraction}")
        count = int(self.ref_slope_count if count is None else count)
        if count < 1:
            raise ValueError("count must be at least 1")
        image = self._average_publications("wfs", count, timeout)
        image = np.where(image > self._shwfs_threshold(), image, 0.0)

        # Same positions as in the centroiding kernels; sub-apertures that do
        # not fit on the image read 0 there and are not valid.
        n_reg, int_n = int(self.num_regions), int(self.region_size)
        starts = [int(round(np.float32(self.sub_ap_spacing) * i)) for i in range(n_reg)]
        flux = np.zeros((n_reg, n_reg))
        for i, row in enumerate(starts):
            for j, col in enumerate(starts):
                y, x = row + int(self.offset_y), col + int(self.offset_x)
                if (
                    y >= 0
                    and x >= 0
                    and y + int_n <= image.shape[0]
                    and x + int_n <= image.shape[1]
                ):
                    flux[i, j] = image[y : y + int_n, x : x + int_n].sum()
        if not flux.max() > 0:
            raise ValueError("No sub-aperture has flux above the threshold")
        valid = flux >= flux_fraction * flux.max()
        mask = np.concatenate([valid, valid])  # x slopes, then y slopes
        self.set_valid_sub_aps(mask)
        getattr(self, "logger", logger).info(
            "Measured %s of %s valid sub-apertures (flux_fraction=%s)",
            int(valid.sum()),
            valid.size,
            flux_fraction,
        )
        return mask

    def save_valid_sub_aps(self, filename=""):
        """
        Save the valid sub-aperture mask to a file.

        Parameters
        ----------
        filename : str, optional
            File to save the valid sub-aperture mask to. If not specified, uses the configured valid_sub_aps_file.
        """
        component_logger = getattr(self, "logger", logger)
        try:
            if filename == "":
                filename = self.valid_sub_aps_file
            if filename == "":
                raise ValueError("No valid_sub_aps filename provided")
            save_calibration(filename, self.valid_sub_aps, "valid_sub_aps", wfs_type=self.wfs_type)
            component_logger.info("Saved valid sub-aperture mask to %s", filename)
        except Exception:
            component_logger.exception(
                "Failed to save valid sub-aperture mask to %s",
                filename or getattr(self, "valid_sub_aps_file", ""),
            )
            raise
        return

    def load_valid_sub_aps(self, filename=""):
        """
        Load the valid sub-aperture mask from a file.

        Parameters
        ----------
        filename : str, optional
            File to load the valid sub-aperture mask from. If not specified, uses the configured valid_sub_aps_file.
        """
        # If no file given, first try reference slopes file
        component_logger = getattr(self, "logger", logger)
        try:
            if filename == "":
                filename = self.valid_sub_aps_file
            if filename == "":
                valid_sub_aps = np.ones_like(self.valid_sub_aps)
                component_logger.info("No valid_sub_aps file configured; using all-true mask")
            else:
                valid_sub_aps = load_component_calibration(
                    filename,
                    "valid_sub_aps",
                    getattr(self, "legacy_calibration", None),
                    self._slope_map_from_legacy,
                    component_logger,
                )
                self._check_slope_map_shape(filename, valid_sub_aps)
                component_logger.info("Loaded valid sub-aperture mask from %s", filename)

            self.set_valid_sub_aps(valid_sub_aps)
        except Exception:
            component_logger.exception(
                "Failed to load valid sub-aperture mask from %s",
                filename or getattr(self, "valid_sub_aps_file", ""),
            )
            raise

        return

    def _average_publications(self, stream_name, count, timeout):
        """Average the next ``count`` writes of a stream, as float64 on the host.

        Reads snapshots without consuming them, so the worker thread still
        sees every frame.
        """
        stream = self._stream_object(stream_name)
        after = int(stream.count)
        accum = None
        for index in range(count):
            try:
                publication = stream.read_after_publication(after, timeout=timeout)
            except TimeoutError as exc:
                raise TimeoutError(
                    f"No new {stream_name!r} frame within {timeout} s ({index} of {count} "
                    "received); are the WFS and slopes components running?"
                ) from exc
            after = int(publication.count)
            frame = _host_array(publication.payload)
            if accum is None:
                accum = np.zeros(frame.shape, dtype=np.float64)
            accum += frame
        return accum / count

    def take_ref_slopes(self, timeout=30.0):
        """
        Take reference slopes by averaging multiple slope measurements. Number of measurements
        set by ref_slope_count variable.

        The reference is first reset to zero, then the next ``ref_slope_count``
        publications of the ``signal`` stream (all computed with the zero
        reference) are averaged. Each publication is a private snapshot, so
        the worker thread keeps running meanwhile. GPU-backed signal streams
        (torch tensors) are copied to the host.

        If it fails or is interrupted, the previous reference is put back.

        Parameters
        ----------
        timeout : float, optional
            Longest wait for each frame, in seconds, before ``TimeoutError``.
            ``None`` waits forever. Default is 30.
        """
        component_logger = getattr(self, "logger", logger)
        previous = None
        try:
            count = int(self.ref_slope_count)
            if count < 1:
                raise ValueError("ref_slope_count must be at least 1")
            component_logger.info("Taking reference slopes using %s frames", count)
            # set_ref_slopes waits for any frame in flight, so every
            # publication after this count used the zero reference.
            previous = self.ref_slopes
            self.set_ref_slopes(np.zeros_like(previous))
            mean_signal = self._average_publications("signal", count, timeout)
            ref_slopes = self.compute_signal_2d(
                mean_signal.astype(self.signal_dtype),
                out=np.zeros(self.ref_slopes.shape, dtype=self.signal_dtype),
            )
            self.set_ref_slopes(ref_slopes)
            previous = None
            component_logger.info("Completed reference slope acquisition")
        except Exception:
            component_logger.exception("Failed to take reference slopes")
            raise
        finally:
            if previous is not None:
                self.set_ref_slopes(previous)
        return

    def set_ref_slopes(self, ref_slopes):
        """
        Set the reference slopes.

        Parameters
        ----------
        ref_slopes : numpy.ndarray
            Reference slopes.
        """
        component_logger = getattr(self, "logger", logger)
        try:
            ref_slopes = _host_array(ref_slopes).astype(self.signal_dtype)
            ref_slopes_1d = None
            if self.wfs_type == "pywfs":
                # Build the 1-D reference completely before publishing it, so
                # the worker never reads a partially filled array.
                slopemask = self.valid_sub_aps[:, : self.valid_sub_aps.shape[1] // 2]
                half = ref_slopes.shape[1] // 2
                ref_slopes_1d = np.concatenate(
                    [ref_slopes[:, :half][slopemask], ref_slopes[:, half:][slopemask]]
                ).astype(self.signal_dtype)
            with self._signal_lock:
                self.ref_slopes = ref_slopes
                if ref_slopes_1d is not None:
                    self.ref_slopes_1d = ref_slopes_1d
                self._invalidate_gpu_pywfs_cache(masks=False)
            component_logger.info("Updated reference slopes")
        except Exception:
            component_logger.exception("Failed to update reference slopes")
            raise

        return

    def save_ref_slopes(self, filename=""):
        """
        Save the reference slopes to a file.

        Parameters
        ----------
        filename : str, optional
            File to save the reference slopes to. If not specified, uses the configured ref_slopes_file.
        """
        component_logger = getattr(self, "logger", logger)
        try:
            if filename == "":
                filename = self.ref_slopes_file
            if filename == "":
                raise ValueError("No reference slopes filename provided")
            metadata = {"wfs_type": self.wfs_type}
            if self.wfs_type == "shwfs":
                metadata.update(
                    sub_aperture_size=int(self.region_size),
                    centroider=getattr(self, "centroider", "cog"),
                )
            save_calibration(filename, self.ref_slopes, "ref_slopes", **metadata)
            component_logger.info("Saved reference slopes to %s", filename)
        except Exception:
            component_logger.exception(
                "Failed to save reference slopes to %s",
                filename or getattr(self, "ref_slopes_file", ""),
            )
            raise
        return

    def load_ref_slopes(self, filename=""):
        """
        Load the reference slopes from a file.

        Parameters
        ----------
        filename : str, optional
            File to load the reference slopes from. If not specified, uses the configured ref_slopes_file.
        """
        # If no file given, first try reference slopes file
        component_logger = getattr(self, "logger", logger)
        try:
            if filename == "":
                filename = self.ref_slopes_file
            if filename == "":
                ref_slopes = np.zeros_like(self.ref_slopes)
                component_logger.info("No reference slopes file configured; using zeros")
            else:
                ref_slopes = load_component_calibration(
                    filename,
                    "ref_slopes",
                    getattr(self, "legacy_calibration", None),
                    lambda data, frame: self._ref_slopes_from_legacy(data, frame, filename),
                    component_logger,
                )
                self._check_slope_map_shape(filename, ref_slopes)
                component_logger.info("Loaded reference slopes from %s", filename)

            self.set_ref_slopes(ref_slopes)
        except Exception:
            component_logger.exception(
                "Failed to load reference slopes from %s",
                filename or getattr(self, "ref_slopes_file", ""),
            )
            raise
        return

    def _swap_pywfs_halves(self) -> bool:
        """Whether a 1.x ``"xy"`` PYWFS slope map swaps its halves (default pupils)."""

        conf = getattr(self, "conf", None) or {}
        return self.wfs_type == "pywfs" and "pupils" not in conf

    def _slope_map_from_legacy(self, data, legacy_frame):
        return slope_map_from_legacy(
            data, legacy_frame, self.wfs_type, swap_pywfs_halves=self._swap_pywfs_halves()
        )

    def _ref_slopes_from_legacy(self, data, legacy_frame, filename):
        if self.wfs_type == "shwfs":
            return shwfs_ref_slopes_from_legacy(
                data,
                legacy_frame,
                int(self.region_size),
                centroider=getattr(self, "centroider", "cog"),
                has_reference_image=getattr(self, "reference_image", None) is not None,
                path=str(filename),
            )
        return self._slope_map_from_legacy(data, legacy_frame)

    def _check_slope_map_shape(self, filename, slope_map) -> None:
        expected = tuple(np.shape(self.valid_sub_aps))
        if tuple(np.shape(slope_map)) != expected:
            raise CalibrationError(
                f"{filename} has shape {np.shape(slope_map)}; this {self.wfs_type.upper()} "
                f"geometry needs {expected}"
            )

    def _invalidate_gpu_pywfs_cache(self, *, masks: bool = True, ref: bool = True) -> None:
        """Drop cached device copies of the PYWFS masks and/or reference slopes."""

        if masks:
            self._gpu_pywfs_masks = None
        if ref:
            self._gpu_pywfs_ref = None

    def _gpu_pywfs_tensors(self):
        """Return device-resident PYWFS masks, slopes buffer and reference slopes.

        Uploading the pupil masks and reference slopes every frame dominated the
        GPU slopes path (#64), so they are uploaded once and rebuilt only when
        their source arrays change. ``compute_pupils_mask`` and
        ``set_ref_slopes`` invalidate the cache explicitly; the cache is also
        keyed on the identity of the source arrays and the device, so a direct
        reassignment of ``p*mask``, ``slopes_arr_1d`` or ``ref_slopes_1d`` is
        picked up too. In-place edits of those arrays must go through the
        setters (or call ``_invalidate_gpu_pywfs_cache``).
        """

        import torch

        device = self.gpu_device
        mask_sources = (self.p1mask, self.p2mask, self.p3mask, self.p4mask, self.slopes_arr_1d)
        masks = getattr(self, "_gpu_pywfs_masks", None)
        if (
            masks is None
            or masks["device"] != device
            or any(a is not b for a, b in zip(masks["sources"], mask_sources))
        ):
            # Integer indices (row-major, same order as boolean masking) avoid a
            # per-frame mask compaction and its host synchronization.
            indices = tuple(
                torch.as_tensor(np.flatnonzero(mask), dtype=torch.long, device=device)
                for mask in mask_sources[:4]
            )
            slopes = torch.as_tensor(self.slopes_arr_1d, dtype=torch.float32, device=device)
            masks = {
                "device": device,
                "sources": mask_sources,
                "indices": indices,
                "slopes": slopes,
            }
            self._gpu_pywfs_masks = masks

        ref = getattr(self, "_gpu_pywfs_ref", None)
        if ref is None or ref["device"] != device or ref["source"] is not self.ref_slopes_1d:
            ref = {
                "device": device,
                "source": self.ref_slopes_1d,
                "tensor": torch.as_tensor(self.ref_slopes_1d, dtype=torch.float32, device=device),
            }
            self._gpu_pywfs_ref = ref

        return masks["indices"], masks["slopes"], ref["tensor"]

    def _pywfs_cuda_graph(self, torch, image, indices):
        """Return the CUDA graph of the PYWFS slopes for ``image``, or ``None``.

        Built on first use (``warmup`` does that at construction) and rebuilt
        when the pupil indices, the image shape or dtype, or the device
        change. Non-CUDA devices, and images or devices the capture fails on,
        get ``None`` and the eager path; a failed key is not retried.
        """

        device = torch.device(self.gpu_device)
        if device.type != "cuda":
            return None
        if isinstance(image, torch.Tensor):
            dtype = image.dtype
        else:
            try:
                dtype = torch.from_numpy(np.empty(0, dtype=np.asarray(image).dtype)).dtype
            except TypeError:
                return None
        key = (device, tuple(image.shape), dtype)
        cached = self.__dict__.get("_pywfs_graph")
        if (
            cached is not None
            and cached[0] == key
            and all(a is b for a, b in zip(cached[1], indices))
        ):
            return cached[2]
        graph = None
        try:
            graph = _PywfsCudaGraph(
                torch, device, tuple(image.shape), dtype, indices, self.num_pixels_in_pupils
            )
        except Exception as exc:
            getattr(self, "logger", logger).warning(
                "PYWFS CUDA graph capture failed (%s); computing the slopes eagerly", exc
            )
        self._pywfs_graph = (key, indices, graph)
        return graph

    def _compute_slopes_pywfs_gpu(self, image):
        """Run the torch PYWFS kernel on ``gpu_device`` and return a device tensor.

        ``image`` is a torch tensor when the ``wfs`` stream is GPU-backed and a
        NumPy array when the WFS producer created a CPU stream; the latter is
        copied to the device here.
        """

        import torch

        (p1, p2, p3, p4), slopes, ref_slopes = self._gpu_pywfs_tensors()
        graph = self._pywfs_cuda_graph(torch, image, (p1, p2, p3, p4))
        if graph is not None:
            return graph.run(image, ref_slopes)
        if isinstance(image, np.ndarray):
            image = torch.as_tensor(image, device=self.gpu_device)
        return compute_slopes_pywfs_torch(
            image.reshape(-1),
            p1_mask=p1,
            p2_mask=p2,
            p3_mask=p3,
            p4_mask=p4,
            num_pixels_in_pupils=self.num_pixels_in_pupils,
            slopes=slopes,
            ref_slopes=ref_slopes,
        )

    def _configure_shwfs_centroider(self) -> None:
        """Read the SHWFS centroider settings and preallocate its buffers."""

        conf = getattr(self, "conf", None) or {}
        centroider = set_from_config(conf, "centroider", "cog").lower()
        if centroider not in SHWFS_CENTROIDERS:
            raise ValueError(
                f"slopes: unsupported centroider '{centroider}', expected one of "
                f"{', '.join(SHWFS_CENTROIDERS)}"
            )
        self.centroider = centroider
        int_n = int(self.region_size)
        self.wcog_fwhm = set_from_config(conf, "wcog_fwhm", float(int_n) / 2.0)
        if self.wcog_fwhm <= 0:
            raise ValueError(f"slopes: 'wcog_fwhm' must be > 0, got {self.wcog_fwhm}")
        self.wcog_spot_fwhm = set_from_config(conf, "wcog_spot_fwhm", 0.0)
        if self.wcog_spot_fwhm < 0:
            raise ValueError(f"slopes: 'wcog_spot_fwhm' must be >= 0, got {self.wcog_spot_fwhm}")
        self.correlation_search_radius = set_from_config(
            conf, "correlation_search_radius", max(1, int_n // 4)
        )
        self.reference_image_file = set_from_config(conf, "reference_image_file", "")

        self._correlation_radius()

        self._shwfs_coords = shwfs_subaperture_coords(int_n)
        self._shwfs_slopes = np.zeros(self.ref_slopes.shape, dtype=np.float32)
        self._shwfs_centre_positions = np.zeros(self.ref_slopes.shape, dtype=np.float32)
        self._wcog_weights_cache = None
        self._corr_windows = np.empty((int(self.num_regions), int_n, int_n), dtype=np.float32)
        self.num_threads = set_from_config(conf, "num_threads", 1)
        self._shwfs_products = None
        self._warned_missing_reference = False
        self.reference_image = None
        if self.reference_image_file:
            self.load_reference_image()

    @property
    def num_threads(self) -> int:
        """Threads the correlation centroider uses (1 when more are not possible)."""

        return self._num_threads

    @num_threads.setter
    def num_threads(self, requested) -> None:
        self._num_threads = self._usable_threads(requested)

    def _usable_threads(self, requested) -> int:
        """Return how many threads the centroider may use, at most ``requested``."""

        requested = int(requested)
        if requested < 1:
            raise ValueError(f"slopes: 'num_threads' must be >= 1, got {requested}")
        if requested == 1:
            return 1
        component_logger = getattr(self, "logger", logger)
        if self.centroider != "correlation":
            component_logger.warning(
                "slopes: num_threads applies to the correlation centroider only; ignoring it"
            )
            return 1
        if threadsafe_numba_layer() is None:
            component_logger.warning(
                "slopes: num_threads=%s needs numba's omp or tbb threading layer, and neither "
                "is available; using one thread",
                requested,
            )
            return 1
        available = int(numba.config.NUMBA_NUM_THREADS)
        if requested > available:
            component_logger.warning(
                "slopes: num_threads=%s exceeds the %s threads numba may use",
                requested,
                available,
            )
        return min(requested, available)

    def _correlation_radius(self) -> int:
        """Return the validated correlation search radius."""

        int_n = int(self.region_size)
        radius = int(self.correlation_search_radius)
        if radius < 1 or int_n - 2 * radius < 2:
            raise ValueError(
                "slopes: 'correlation_search_radius' must be >= 1 and leave a template of "
                f"at least 2 pixels (sub-aperture size {int_n}), got {radius}"
            )
        return radius

    def _wcog_weights(self, centers):
        """Return the per-sub-aperture WCoG weights, rebuilt when centres or FWHM change."""

        fwhm = float(self.wcog_fwhm)
        if fwhm <= 0:
            raise ValueError(f"slopes: 'wcog_fwhm' must be > 0, got {fwhm}")
        cache = self._wcog_weights_cache
        if cache is not None and cache[0] is centers and cache[1] == fwhm:
            return cache[2], cache[3]
        n_reg, int_n = int(self.num_regions), int(self.region_size)
        weights_x = np.empty((n_reg, n_reg, int_n), dtype=np.float32)
        weights_y = np.empty_like(weights_x)
        sigma = fwhm / FWHM_PER_SIGMA
        build_shwfs_wcog_weights_numba(
            self._shwfs_coords,
            centers,
            np.float32(1.0 / (2.0 * sigma * sigma)),
            weights_x,
            weights_y,
        )
        self._wcog_weights_cache = (centers, fwhm, weights_x, weights_y)
        return weights_x, weights_y

    def _shwfs_threshold(self) -> np.float32:
        return np.float32(self.image_noise * self.shwfs_contrast)

    def _shwfs_reference_products(self, threshold):
        """Return the products derived from the reference image, or ``None``.

        The tuple ``(reference_image, threshold, radius, ref_positions,
        templates, template_flux, scores)`` holds the thresholded CoG of each
        reference spot, the correlation templates and a score buffer sized for
        ``radius``. It depends on the reference image, the threshold and the
        search radius, is rebuilt only when one of those changes, and is
        swapped in as a single object so a concurrent update cannot hand the
        kernel mismatched buffers.
        """

        reference_image = self.reference_image
        if reference_image is None:
            return None
        radius = self._correlation_radius()
        threshold = float(threshold)
        products = self._shwfs_products
        if (
            products is not None
            and products[0] is reference_image
            and products[1] == threshold
            and products[2] == radius
        ):
            return products

        int_n = int(self.region_size)
        n_reg = int(self.num_regions)
        spacing = np.float32(self.sub_ap_spacing)
        zeros = np.zeros(self.ref_slopes.shape, dtype=np.float32)
        ref_positions = compute_slopes_shwfs_optim_numba(
            reference_image,
            zeros.copy(),
            zeros,
            np.float32(threshold),
            spacing,
            np.meshgrid(self._shwfs_coords, self._shwfs_coords)[0],
            self.offset_x,
            self.offset_y,
            int_n,
        ).astype(np.float32)
        core = int_n - 2 * radius
        templates = np.zeros((n_reg, n_reg, core, core), dtype=np.float32)
        template_flux = np.zeros((n_reg, n_reg), dtype=np.float32)
        build_shwfs_correlation_templates_numba(
            reference_image,
            np.float32(threshold),
            spacing,
            self.offset_x,
            self.offset_y,
            int_n,
            radius,
            templates,
            template_flux,
        )
        scores = np.empty((n_reg, 2 * radius + 1, 2 * radius + 1), dtype=np.float64)
        products = (
            reference_image,
            threshold,
            radius,
            ref_positions,
            templates,
            template_flux,
            scores,
        )
        self._shwfs_products = products
        return products

    def set_reference_image(self, reference_image):
        """
        Set the SHWFS reference image.

        The ``"correlation"`` centroider cuts one template per sub-aperture
        from it, and the ``"wcog"`` centroider centres each Gaussian weight on
        the thresholded CoG of its reference spot. Take (or load) reference
        slopes afterwards so the residual offsets are removed.

        Parameters
        ----------
        reference_image : numpy.ndarray
            Dark-subtracted WFS frame with the shape of the ``wfs`` stream.
        """
        component_logger = getattr(self, "logger", logger)
        reference_image = np.asarray(reference_image, dtype=np.float32)
        expected = tuple(getattr(self, "image_shape", reference_image.shape))
        if reference_image.shape != expected:
            raise ValueError(
                f"Reference image shape {reference_image.shape} does not match WFS shape {expected}"
            )
        self.reference_image = np.ascontiguousarray(reference_image).copy()
        self._warned_missing_reference = False
        self._shwfs_reference_products(self._shwfs_threshold())
        component_logger.info("Set SHWFS reference image shape=%s", reference_image.shape)

    def take_reference_image(self, count=None, timeout=30.0):
        """
        Average the next WFS frames into the SHWFS reference image.

        Parameters
        ----------
        count : int, optional
            Number of frames to average. Defaults to ``ref_slope_count``.
        timeout : float, optional
            Longest wait for each frame, in seconds, before ``TimeoutError``.
            ``None`` waits forever. Default is 30.
        """
        count = int(self.ref_slope_count if count is None else count)
        if count < 1:
            raise ValueError("count must be at least 1")
        self.set_reference_image(self._average_publications("wfs", count, timeout))

    def save_reference_image(self, filename=""):
        """
        Save the SHWFS reference image to a file.

        Parameters
        ----------
        filename : str, optional
            Destination. Defaults to the configured ``reference_image_file``.
        """
        if filename == "":
            filename = self.reference_image_file
        if filename == "":
            raise ValueError("No reference image filename provided")
        if self.reference_image is None:
            raise ValueError("No reference image to save")
        save_calibration(filename, self.reference_image, "reference_image")
        getattr(self, "logger", logger).info("Saved SHWFS reference image to %s", filename)

    def load_reference_image(self, filename=""):
        """
        Load the SHWFS reference image from a file.

        Parameters
        ----------
        filename : str, optional
            Source file. Defaults to the configured ``reference_image_file``.
        """
        if filename == "":
            filename = self.reference_image_file
        if filename == "":
            raise ValueError("No reference image filename provided")
        self.set_reference_image(
            load_component_calibration(
                filename,
                "reference_image",
                getattr(self, "legacy_calibration", None),
                image_from_legacy,
                getattr(self, "logger", logger),
            )
        )

    def _compute_slopes_shwfs(self, image):
        """Run the configured SHWFS centroider and return the 2D slopes array."""

        threshold = self._shwfs_threshold()
        spacing = np.float32(self.sub_ap_spacing)
        int_n = int(self.region_size)
        centroider = getattr(self, "centroider", "cog")
        if centroider == "cog":
            return compute_slopes_shwfs_optim_numba(
                image=image,
                slopes=self._shwfs_slopes,
                unaberrated_slopes=self.ref_slopes,
                threshold=threshold,
                spacing=spacing,
                xvals=self.xvals,
                offset_x=self.offset_x,
                offset_y=self.offset_y,
                int_n=int_n,
            )

        products = self._shwfs_reference_products(threshold)
        if centroider == "wcog":
            centers = self._shwfs_centre_positions if products is None else products[3]
            weights_x, weights_y = self._wcog_weights(centers)
            return compute_slopes_shwfs_wcog_numba(
                image,
                self._shwfs_slopes,
                self.ref_slopes,
                threshold,
                spacing,
                self._shwfs_coords,
                self.offset_x,
                self.offset_y,
                int_n,
                centers,
                weights_x,
                weights_y,
                np.float32(wcog_gain_correction(self.wcog_fwhm, self.wcog_spot_fwhm)),
            )

        if products is None:
            if not self._warned_missing_reference:
                getattr(self, "logger", logger).warning(
                    "Correlation centroider has no reference image; publishing zero slopes "
                    "until one is set (take_reference_image / reference_image_file)"
                )
                self._warned_missing_reference = True
            self._shwfs_slopes.fill(0.0)
            return self._shwfs_slopes
        _, _, radius, ref_positions, templates, template_flux, scores = products
        args = (
            image,
            self._shwfs_slopes,
            self.ref_slopes,
            threshold,
            spacing,
            self.offset_x,
            self.offset_y,
            int_n,
            templates,
            template_flux,
            ref_positions,
            radius,
        )
        if self.num_threads == 1:
            return compute_slopes_shwfs_correlation_numba(*args, self._corr_windows[0], scores[0])
        # The number of threads is a setting of the calling thread.
        previous = numba.get_num_threads()
        numba.set_num_threads(self.num_threads)
        try:
            return compute_slopes_shwfs_correlation_parallel_numba(
                *args, self._corr_windows, scores
            )
        finally:
            numba.set_num_threads(previous)

    def compute_signal(self):
        """
        Compute the signal from the WFS image.
        """
        image = self.read_stream("wfs", out=self._image_buffer)
        if self.signal_type != "slopes":
            raise ValueError(f"slopes: unsupported signal_type {self.signal_type!r}")
        # Hold the lock only while processing, not while waiting for a frame,
        # so set_pupils / set_ref_slopes never swap buffers mid-frame.
        with self._signal_lock:
            slope_signal, signal_2d = self._process_image(image)
            self.write_stream("signal", slope_signal)
            self.write_stream("signal_2d", signal_2d)

        return

    def warmup(self) -> None:
        """Run the per-frame processing once on a dark frame, without publishing.

        Runs at the end of ``__init__``, so the first :meth:`compute_signal`
        after :meth:`start` does not stall while numba compiles the
        configured slope kernel (or while torch initialises the GPU path).
        The frame is zeros with the shape and dtype of the ``wfs`` read
        buffer, on the GPU when the ``wfs`` stream is GPU-attached, so the
        kernels see the same types as real frames. Nothing is written to a
        stream; the work buffers it fills are overwritten by the next frame.
        Call it again after changing the centroider or reference image.
        """

        if self.signal_type != "slopes":
            return
        component_logger = getattr(self, "logger", logger)
        start = time.perf_counter()
        try:
            image = np.zeros_like(self._image_buffer)
            if getattr(self.wfs_shm, "gpu_device", None) is not None:
                import torch

                image = torch.from_numpy(image).to(self.gpu_device)
            with self._signal_lock:
                self._process_image(image)
        except Exception:
            component_logger.warning(
                "Could not warm up the slope computation; the first frame will compile it",
                exc_info=True,
            )
        component_logger.info("Warmed up slopes kernels in %.3f s", time.perf_counter() - start)

    def _process_image(self, image):
        """Return ``(signal, signal_2d)`` for one WFS image (caller holds the lock)."""

        if self.wfs_type == "pywfs":
            if self.gpu_device is not None and gpu_torch_available():
                slope_signal = self._compute_slopes_pywfs_gpu(image)
            else:
                p1_indices, p2_indices, p3_indices, p4_indices = self._pywfs_pupil_indices()
                slope_signal = compute_slopes_pywfs_indexed_numba(
                    image.ravel(),
                    p1_indices,
                    p2_indices,
                    p3_indices,
                    p4_indices,
                    self.p1,
                    self.p2,
                    self.p3,
                    self.p4,
                    self.tmp1,
                    self.tmp2,
                    self.num_pixels_in_pupils,
                    self.slopes_arr_1d,
                    self.ref_slopes_1d,
                )
        elif self.wfs_type == "shwfs":
            slope_signal = self._gather_valid_slopes(self._compute_slopes_shwfs(image))
        if isinstance(slope_signal, np.ndarray):
            signal_host = slope_signal
        else:
            # GPU PYWFS result: write the device tensor to a GPU-backed
            # signal stream, NumPy otherwise; signal_2d is built on the host.
            signal_host = slope_signal.cpu().numpy()
            if getattr(self.signal, "gpu_device", None) is None:
                slope_signal = signal_host
        return slope_signal, self.compute_signal_2d(signal_host)

    def _pywfs_pupil_indices(self):
        """Return the flat pixel indices of the four PYWFS pupils.

        Cached on the identity of the ``p*mask`` arrays, which
        ``compute_pupils_mask`` replaces (``set_pupils`` validates their
        sizes), so the indices are rebuilt only when the geometry changes.
        """

        masks = (self.p1mask, self.p2mask, self.p3mask, self.p4mask)
        cache = self.__dict__.get("_pywfs_index_cache")
        if cache is None or any(a is not b for a, b in zip(cache[0], masks)):
            cache = (masks, tuple(np.flatnonzero(mask) for mask in masks))
            self._pywfs_index_cache = cache
        return cache[1]

    def _gather_valid_slopes(self, slopes):
        """Return ``slopes[valid_sub_aps]`` in a reused buffer (no per-frame allocation).

        The flat indices and output buffer are cached on the identity of
        ``valid_sub_aps``; ``set_valid_sub_aps`` replaces the array, which
        rebuilds them. Edit the mask through ``set_valid_sub_aps``, not in
        place.
        """

        valid = self.valid_sub_aps
        cache = self.__dict__.get("_valid_gather_cache")
        if cache is None or cache[0] is not valid or cache[1] != slopes.shape:
            if valid.shape != slopes.shape:
                raise ValueError(
                    f"valid_sub_aps shape {valid.shape} does not match slopes shape {slopes.shape}"
                )
            indices = np.flatnonzero(valid)
            cache = (valid, slopes.shape, indices, np.empty(indices.size, dtype=np.float32))
            self._valid_gather_cache = cache
        # mode="clip" avoids the temporary that the default mode="raise"
        # buffers through when ``out`` is given; the indices are always valid.
        return np.take(slopes, cache[2], out=cache[3], mode="clip")

    def compute_image_noise(self):
        """
        Compute the image noise. Useful to set a good SNR cutoff for SHWFS
        """
        component_logger = getattr(self, "logger", logger)
        try:
            img = self.read_image()
            if img[img < 0].size > 0:
                self.image_noise = compute_fwhm_dark_subtracted_image(img) / 2
                component_logger.info("Computed image noise=%s", self.image_noise)
            else:
                logger.warning("Image is not dark subtracted")
        except Exception:
            component_logger.exception("Failed to compute image noise")
            raise
        return

    def set_pupils(self, pupil_locs, pupil_radius):
        """
        Set the pupils' locations and radius. First computes a Pupil Mask, then generates slope mask
        and sets up SHMS of the correct sizes.

        Safe to call on a running instance: the signal worker is held off
        (see ``_signal_lock``) while the masks, the PYWFS work buffers, the
        reference slopes and the signal streams are rebuilt, so it never runs
        a frame with a mix of old and new geometry. Reference slopes whose
        shape no longer matches the new geometry are reset to zero.

        Parameters
        ----------
        pupil_locs : list of tuple
            Pupil centres as ``(x, y)`` = (column, row) of the ``wfs`` image,
            in the order described for the ``pupils`` config key.
        pupil_radius : int
            Radius of the pupils.
        """
        component_logger = getattr(self, "logger", logger)
        try:
            with self._signal_lock:
                self.pupil_locs = pupil_locs
                self.pupil_radius = pupil_radius
                self.compute_pupils_mask()
                if self.signal_type == "slopes":
                    self.signal_size = np.count_nonzero(self.pupil_mask) // 2
                    slopemask = (
                        self.pupil_mask[
                            self.pupil_locs[0][1] - self.pupil_radius : self.pupil_locs[0][1]
                            + self.pupil_radius,
                            self.pupil_locs[0][0] - self.pupil_radius : self.pupil_locs[0][0]
                            + self.pupil_radius,
                        ]
                        > 0
                    )
                    self.set_valid_sub_aps(np.concatenate([slopemask, slopemask], axis=1))
                    if self.valid_sub_aps_file != "":
                        self.save_valid_sub_aps()
                    self._configure_signal_streams(
                        (self.signal_size,),
                        (self.valid_sub_aps.shape[0], self.valid_sub_aps.shape[1]),
                        rebuild=True,
                    )
                    self._allocate_pywfs_buffers()
            component_logger.info("Configured pupils locs=%s radius=%s", pupil_locs, pupil_radius)
        except Exception:
            component_logger.exception(
                "Failed to set pupils locs=%s radius=%s", pupil_locs, pupil_radius
            )
            raise

        return

    def _allocate_pywfs_buffers(self) -> None:
        """(Re)allocate the PYWFS work buffers and reference slopes for the pupil masks.

        Called by ``set_pupils`` with ``_signal_lock`` held. The numba kernel
        does not bounds-check, so the pupil geometry is validated first: the
        four pupils must hold the same number of pixels, matching the signal
        and valid sub-aperture sizes (overlapping or clipped pupils do not).
        """

        counts = [
            int(np.count_nonzero(mask))
            for mask in (self.p1mask, self.p2mask, self.p3mask, self.p4mask)
        ]
        n = counts[0]
        valid_half = int(np.count_nonzero(self.valid_sub_aps)) // 2
        if n == 0 or len(set(counts)) != 1 or int(self.signal_size) != 2 * n or valid_half != n:
            raise ValueError(
                "slopes: inconsistent PYWFS pupil geometry (pixels per pupil "
                f"{counts}, signal size {int(self.signal_size)}, valid sub-apertures "
                f"{2 * valid_half}); check that the pupils do not overlap"
            )
        self.num_pixels_in_pupils = n
        self.p1 = np.empty(n, dtype=self.signal_dtype)
        self.p2 = np.empty_like(self.p1)
        self.p3 = np.empty_like(self.p1)
        self.p4 = np.empty_like(self.p1)
        self.tmp1, self.tmp2 = np.empty_like(self.p1), np.empty_like(self.p1)
        self.slopes_arr_1d = np.zeros(2 * n, dtype=self.signal_dtype)

        ref_slopes = getattr(self, "ref_slopes", None)
        shape = tuple(self.valid_sub_aps.shape)
        if ref_slopes is None or tuple(np.shape(ref_slopes)) != shape:
            if ref_slopes is not None:
                getattr(self, "logger", logger).warning(
                    "Pupil geometry changed the slopes shape to %s; reference slopes reset to "
                    "zero (take or load new ones)",
                    shape,
                )
            ref_slopes = np.zeros(shape, dtype=self.signal_dtype)
        # Rebuilds ref_slopes_1d for the new masks (and drops the GPU cache).
        self.set_ref_slopes(ref_slopes)

    def compute_pupils_mask(self):
        """
        Compute the mask for the pupils. Assumes circular aperture with obstruction ratio
        set by the central_obscuration_ratio parameter.
        """
        component_logger = getattr(self, "logger", logger)
        try:
            self.pupil_mask = np.zeros(self.image_shape)

            pupil_template = generate_circular_aperture_mask(
                int(np.ceil(2 * self.pupil_radius)),
                self.pupil_radius,
                self.central_obscuration_ratio,
            )
            height, width = self.pupil_mask.shape
            n = pupil_template.shape[0]
            half_n = n // 2

            for i, pupil_loc in enumerate(self.pupil_locs):
                # (x, y) = (column, row) of the pupil centre.
                px, py = pupil_loc

                x_start = px - half_n
                x_end = px + half_n + (n % 2)
                y_start = py - half_n
                y_end = py + half_n + (n % 2)

                if x_start < 0 or y_start < 0 or x_end > width or y_end > height:
                    raise ValueError("The subimage exceeds the bounds of the larger array.")

                self.pupil_mask[y_start:y_end, x_start:x_end] += pupil_template * (i + 1)

            self.p1mask = self.pupil_mask == 1
            self.p2mask = self.pupil_mask == 2
            self.p3mask = self.pupil_mask == 3
            self.p4mask = self.pupil_mask == 4
            self._invalidate_gpu_pywfs_cache(ref=False)
            component_logger.info("Computed pupil masks for %s pupils", len(self.pupil_locs))
        except Exception:
            component_logger.exception("Failed to compute pupil mask")
            raise
        return

    def plot_pupils(self):
        """
        Plot the pupil mask and the masked WFS image to check the pupil setup.

        Returns the figure (not shown); call ``plt.show()`` to display it.
        """
        plt = pyplot()
        fig, (mask_ax, image_ax) = plt.subplots(1, 2, figsize=(12, 5))
        mask_im = mask_ax.imshow(self.pupil_mask, cmap="inferno", origin="lower", aspect="auto")
        fig.colorbar(mask_im, ax=mask_ax)
        mask_ax.set_title("Pupil Mask (Value is Pupil Number)")

        image_im = image_ax.imshow(
            self.pupil_mask * self.read_image(), cmap="inferno", origin="lower", aspect="auto"
        )
        colors = ["g", "b", "orange", "r"]
        for i, (px, py) in enumerate(self.pupil_locs):
            image_ax.axvline(x=px, color=colors[i % len(colors)], alpha=0.6)
            image_ax.axhline(y=py, color=colors[i % len(colors)], alpha=0.6)
        fig.colorbar(image_im, ax=image_ax)
        image_ax.set_title("Pupil Mask * Image")
        return fig

    def _signal_2d_targets(self, valid_sub_aps):
        """Return the flat ``signal_2d`` index of each signal entry, or ``None``.

        Cached for the current ``valid_sub_aps`` array (replaced, never
        edited in place, by ``set_valid_sub_aps``); other masks get ``None``
        and the boolean-mask path. For PYWFS the first half of the signal
        fills the left half of the map and the second half the right half,
        both in row-major order of the slope mask.
        """

        if valid_sub_aps is not self.valid_sub_aps:
            return None
        cache = self.__dict__.get("_signal_2d_cache")
        if cache is not None and cache[0] is valid_sub_aps and cache[1] == self.wfs_type:
            return cache[2]
        targets = None
        if self.wfs_type == "pywfs":
            width = valid_sub_aps.shape[1]
            half = width // 2
            if 2 * half == width:
                rows, cols = np.nonzero(valid_sub_aps[:, :half])
                left = rows * width + cols
                targets = np.concatenate([left, left + half])
        else:
            targets = np.flatnonzero(valid_sub_aps)
        self._signal_2d_cache = (valid_sub_aps, self.wfs_type, targets)
        return targets

    def compute_signal_2d(self, signal, valid_sub_aps=None, out=None):
        """
        Compute the 2D signal from the valid sub-aperture mask.

        Parameters
        ----------
        signal : numpy.ndarray
            Signal to process.
        valid_sub_aps : numpy.ndarray, optional
            Valid sub-aperture mask. If not provided, uses the current valid sub-aperture mask.
        out : numpy.ndarray, optional
            Destination array with the mask's shape. Defaults to the shared
            ``cur_signal_2d`` buffer that ``compute_signal`` publishes from,
            which the worker thread overwrites every frame; pass a private
            array when calling from another thread.

        Returns
        -------
        numpy.ndarray
            2D signal.
        """
        if valid_sub_aps is None:
            valid_sub_aps = self.valid_sub_aps
        if not isinstance(valid_sub_aps, np.ndarray):
            return -1
        if out is None:
            out = self.cur_signal_2d

        targets = self._signal_2d_targets(valid_sub_aps)
        if (
            targets is not None
            and out.flags.c_contiguous
            and out.shape == valid_sub_aps.shape
            and isinstance(signal, np.ndarray)
            and signal.size == targets.size
        ):
            # Integer-index scatter into the flat view: same placement as the
            # boolean-mask assignments below, about 2.5x faster per frame.
            out.reshape(-1)[targets] = signal.reshape(-1)
            return out

        if self.wfs_type == "pywfs":
            slopemask = valid_sub_aps[:, : valid_sub_aps.shape[1] // 2]
            out[:, : valid_sub_aps.shape[1] // 2][slopemask] = signal[: signal.size // 2]
            out[:, valid_sub_aps.shape[1] // 2 :][slopemask] = signal[signal.size // 2 :]
        else:
            out[valid_sub_aps] = signal
        return out


if __name__ == "__main__":
    launch_component(SlopesProcess, "slopes", start=True)
