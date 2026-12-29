"""Zero-dependency ctypes bindings to libitm_core (C++20 / CUDA FVM solver)."""

from __future__ import annotations

import ctypes
import os
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import Sequence


class ShapeType(IntEnum):
    CIRCULAR = 0
    RECTANGULAR = 1
    TRAPEZOIDAL = 2
    EGG = 3
    HORSESHOE = 4
    TABULATED = 5


class BoundaryType(IntEnum):
    TRANSMISSIVE = 0
    REFLECTIVE_WALL = 1
    CONSTANT_DEPTH = 2
    CONSTANT_DISCHARGE = 3


class CavitationModel(IntEnum):
    NONE_VENTILATED = 0
    BAROTROPIC_HEM = 1


class _ItmSimResult(ctypes.Structure):
    _fields_ = [
        ("final_time", ctypes.c_double),
        ("total_steps", ctypes.c_int64),
        ("initial_volume", ctypes.c_double),
        ("final_volume", ctypes.c_double),
        ("cumulative_net_inflow", ctypes.c_double),
        ("mass_balance_error_abs", ctypes.c_double),
        ("mass_balance_error_rel", ctypes.c_double),
        ("wall_time_seconds", ctypes.c_double),
        ("million_cell_updates_per_sec", ctypes.c_double),
        ("peak_head_ever", ctypes.c_double),
        ("min_head_ever", ctypes.c_double),
        ("max_vapor_fraction_ever", ctypes.c_double),
        ("max_cavity_volume_ever", ctypes.c_double),
        ("used_gpu", ctypes.c_int32),
    ]


@dataclass
class SimResult:
    final_time: float
    total_steps: int
    initial_volume: float
    final_volume: float
    cumulative_net_inflow: float
    mass_balance_error_abs: float
    mass_balance_error_rel: float
    wall_time_seconds: float
    million_cell_updates_per_sec: float
    peak_head_ever: float
    min_head_ever: float
    max_vapor_fraction_ever: float
    max_cavity_volume_ever: float
    used_gpu: bool


def _load_library() -> ctypes.CDLL:
    env_path = os.environ.get("ITM_CORE_LIB")
    candidates = []
    if env_path:
        candidates.append(Path(env_path))

    repo_root = Path(__file__).resolve().parents[2]
    libnames = ("libitm_core.so", "libitm_core.dylib", "itm_core.dll", "libitm_core.dll")
    for build_dir in ("build-cuda", "build"):
        for subdir in ("", "Release", "RelWithDebInfo", "Debug"):
            base = repo_root / build_dir / subdir if subdir else repo_root / build_dir
            for libname in libnames:
                candidates.append(base / libname)

    for path in candidates:
        if path.exists():
            lib = ctypes.CDLL(str(path))
            _configure_signatures(lib)
            return lib

    raise FileNotFoundError(
        "Could not locate libitm_core shared library. Build with CMake or set ITM_CORE_LIB."
    )


def _configure_signatures(lib: ctypes.CDLL) -> None:
    c_d = ctypes.c_double
    c_dp = ctypes.POINTER(ctypes.c_double)
    c_i32 = ctypes.c_int32
    c_i64 = ctypes.c_int64
    c_vp = ctypes.c_void_p

    lib.itm_cuda_available.argtypes = []
    lib.itm_cuda_available.restype = c_i32

    lib.itm_solver_create.argtypes = [
        c_i32, c_d, c_d, c_d, c_i32,
        c_d, c_d, c_d, c_d, c_d, c_i32,
    ]
    lib.itm_solver_create.restype = c_vp

    lib.itm_solver_create_tabulated.argtypes = [
        c_dp, c_dp, c_i32, c_i32,
        c_d, c_d, c_d, c_d, c_d, c_i32,
    ]
    lib.itm_solver_create_tabulated.restype = c_vp

    lib.itm_solver_destroy.argtypes = [c_vp]
    lib.itm_solver_destroy.restype = None

    lib.itm_solver_set_bcs.argtypes = [c_vp, c_i32, c_d, c_i32, c_d]
    lib.itm_solver_set_bcs.restype = c_i32

    lib.itm_solver_set_spatial_order.argtypes = [c_vp, c_i32]
    lib.itm_solver_set_spatial_order.restype = c_i32

    lib.itm_solver_set_pressurization_stencil.argtypes = [c_vp, c_i32]
    lib.itm_solver_set_pressurization_stencil.restype = c_i32

    lib.itm_solver_set_cavitation.argtypes = [c_vp, c_i32, c_d, c_d]
    lib.itm_solver_set_cavitation.restype = c_i32

    lib.itm_solver_init_uniform.argtypes = [c_vp, c_d, c_d]
    lib.itm_solver_init_uniform.restype = c_i32

    lib.itm_solver_init_lake_at_rest.argtypes = [c_vp, c_d]
    lib.itm_solver_init_lake_at_rest.restype = c_i32

    lib.itm_solver_init_custom.argtypes = [c_vp, c_dp, c_dp, c_i32]
    lib.itm_solver_init_custom.restype = c_i32

    lib.itm_solver_run_until.argtypes = [c_vp, c_d, c_i64, c_i32, ctypes.POINTER(_ItmSimResult)]
    lib.itm_solver_run_until.restype = c_i32

    lib.itm_solver_get_state.argtypes = [c_vp, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_i32]
    lib.itm_solver_get_state.restype = c_i32

    lib.itm_solver_get_vapor_fractions.argtypes = [c_vp, c_dp, c_i32]
    lib.itm_solver_get_vapor_fractions.restype = c_i32

    lib.itm_geometry_eval.argtypes = [
        c_i32, c_d, c_d, c_d, c_i32, c_d, c_d,
        c_dp, c_dp, c_dp, c_dp, c_dp, c_dp,
    ]
    lib.itm_geometry_eval.restype = c_i32


_LIB: ctypes.CDLL | None = None


def _lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is None:
        _LIB = _load_library()
    return _LIB


def cuda_available() -> bool:
    return bool(_lib().itm_cuda_available())


def eval_geometry(
    shape: ShapeType,
    p1: float,
    p2: float = 0.0,
    p3: float = 0.0,
    closed_top: bool = True,
    depth: float = 0.5,
    wave_speed_a: float = 1000.0,
) -> dict[str, float]:
    area = ctypes.c_double()
    top_w = ctypes.c_double()
    perim = ctypes.c_double()
    i1 = ctypes.c_double()
    cel = ctypes.c_double()
    h_rt = ctypes.c_double()
    rc = _lib().itm_geometry_eval(
        int(shape), p1, p2, p3, int(closed_top), depth, wave_speed_a,
        ctypes.byref(area), ctypes.byref(top_w), ctypes.byref(perim),
        ctypes.byref(i1), ctypes.byref(cel), ctypes.byref(h_rt),
    )
    if rc != 0:
        raise RuntimeError(f"itm_geometry_eval failed with code {rc}")
    return {
        "area": area.value,
        "top_width": top_w.value,
        "perimeter": perim.value,
        "i1": i1.value,
        "celerity": cel.value,
        "roundtrip_depth": h_rt.value,
    }


class PipeSolver:
    """High-level Python interface to the compiled C++20/CUDA HLLS-TPA & HEM-Cavitation solver."""

    def __init__(
        self,
        shape: ShapeType,
        p1: float,
        p2: float = 0.0,
        p3: float = 0.0,
        *,
        closed_top: bool = True,
        length: float = 100.0,
        slope: float = 0.0,
        manning_n: float = 0.013,
        wave_speed_a: float = 1000.0,
        cfl: float = 0.8,
        num_cells: int = 100,
    ) -> None:
        self.num_cells = num_cells
        self._handle = _lib().itm_solver_create(
            int(shape), p1, p2, p3, int(closed_top),
            length, slope, manning_n, wave_speed_a, cfl, num_cells,
        )
        if not self._handle:
            raise RuntimeError("Failed to create ItmSolverHandle")

    @classmethod
    def from_tabulated(
        cls,
        eta: Sequence[float],
        width: Sequence[float],
        *,
        closed_top: bool = True,
        length: float = 100.0,
        slope: float = 0.0,
        manning_n: float = 0.013,
        wave_speed_a: float = 1000.0,
        cfl: float = 0.8,
        num_cells: int = 100,
    ) -> "PipeSolver":
        if len(eta) != len(width):
            raise ValueError("eta and width must have the same length")
        n = len(eta)
        arr_t = ctypes.c_double * n
        obj = cls.__new__(cls)
        obj.num_cells = num_cells
        obj._handle = _lib().itm_solver_create_tabulated(
            arr_t(*eta), arr_t(*width), n, int(closed_top),
            length, slope, manning_n, wave_speed_a, cfl, num_cells,
        )
        if not obj._handle:
            raise RuntimeError("Failed to create tabulated ItmSolverHandle")
        return obj

    def __del__(self) -> None:
        handle = getattr(self, "_handle", None)
        if handle:
            _lib().itm_solver_destroy(handle)
            self._handle = None

    def set_bcs(
        self,
        left_type: BoundaryType,
        left_value: float,
        right_type: BoundaryType,
        right_value: float,
    ) -> None:
        rc = _lib().itm_solver_set_bcs(
            self._handle, int(left_type), left_value, int(right_type), right_value
        )
        if rc != 0:
            raise RuntimeError(f"itm_solver_set_bcs failed with code {rc}")

    def set_spatial_order(self, order: int) -> None:
        rc = _lib().itm_solver_set_spatial_order(self._handle, int(order))
        if rc != 0:
            raise RuntimeError(f"itm_solver_set_spatial_order failed with code {rc}")

    def set_pressurization_stencil(self, ns: int) -> None:
        rc = _lib().itm_solver_set_pressurization_stencil(self._handle, int(ns))
        if rc != 0:
            raise RuntimeError(f"itm_solver_set_pressurization_stencil failed with code {rc}")

    def set_cavitation(
        self,
        model: CavitationModel = CavitationModel.BAROTROPIC_HEM,
        vapor_head_hv: float = -10.0,
        cav_wave_speed_ac: float = 5.0,
    ) -> None:
        rc = _lib().itm_solver_set_cavitation(
            self._handle, int(model), float(vapor_head_hv), float(cav_wave_speed_ac)
        )
        if rc != 0:
            raise RuntimeError(f"itm_solver_set_cavitation failed with code {rc}")

    def init_uniform(self, piezometric_depth: float, discharge: float) -> None:
        rc = _lib().itm_solver_init_uniform(self._handle, piezometric_depth, discharge)
        if rc != 0:
            raise RuntimeError(f"itm_solver_init_uniform failed with code {rc}")

    def init_lake_at_rest(self, water_surface_elevation: float) -> None:
        rc = _lib().itm_solver_init_lake_at_rest(self._handle, water_surface_elevation)
        if rc != 0:
            raise RuntimeError(f"itm_solver_init_lake_at_rest failed with code {rc}")

    def init_custom(self, areas: Sequence[float], discharges: Sequence[float]) -> None:
        if len(areas) != self.num_cells or len(discharges) != self.num_cells:
            raise ValueError("areas and discharges must match num_cells")
        arr_t = ctypes.c_double * self.num_cells
        rc = _lib().itm_solver_init_custom(
            self._handle, arr_t(*areas), arr_t(*discharges), self.num_cells
        )
        if rc != 0:
            raise RuntimeError(f"itm_solver_init_custom failed with code {rc}")

    def run_until(
        self, target_time: float, max_steps: int = 10_000_000, prefer_gpu: bool = False
    ) -> SimResult:
        raw = _ItmSimResult()
        rc = _lib().itm_solver_run_until(
            self._handle, target_time, max_steps, int(prefer_gpu), ctypes.byref(raw)
        )
        if rc != 0:
            raise RuntimeError(f"itm_solver_run_until failed with code {rc}")
        return SimResult(
            final_time=raw.final_time,
            total_steps=raw.total_steps,
            initial_volume=raw.initial_volume,
            final_volume=raw.final_volume,
            cumulative_net_inflow=raw.cumulative_net_inflow,
            mass_balance_error_abs=raw.mass_balance_error_abs,
            mass_balance_error_rel=raw.mass_balance_error_rel,
            wall_time_seconds=raw.wall_time_seconds,
            million_cell_updates_per_sec=raw.million_cell_updates_per_sec,
            peak_head_ever=raw.peak_head_ever,
            min_head_ever=raw.min_head_ever,
            max_vapor_fraction_ever=raw.max_vapor_fraction_ever,
            max_cavity_volume_ever=raw.max_cavity_volume_ever,
            used_gpu=bool(raw.used_gpu),
        )

    def get_state(self) -> dict[str, list[float]]:
        n = self.num_cells
        arr_t = ctypes.c_double * n
        x, z, A, Q, y, hgl, vf = arr_t(), arr_t(), arr_t(), arr_t(), arr_t(), arr_t(), arr_t()
        rc = _lib().itm_solver_get_state(self._handle, x, z, A, Q, y, hgl, n)
        if rc != 0:
            raise RuntimeError(f"itm_solver_get_state failed with code {rc}")
        rc2 = _lib().itm_solver_get_vapor_fractions(self._handle, vf, n)
        if rc2 != 0:
            raise RuntimeError(f"itm_solver_get_vapor_fractions failed with code {rc2}")
        return {
            "x": list(x),
            "z_bed": list(z),
            "A": list(A),
            "Q": list(Q),
            "y": list(y),
            "hgl": list(hgl),
            "vapor_fraction": list(vf),
        }
