#!/usr/bin/env python3
"""Standalone (native) ONNX Runtime driver for the multi-bird detector.

Loads the ORT C API directly from the shared library
``lib/libonnxruntime.so`` that ``birdid --download-detector`` fetches for the
platform — NO Python ``onnxruntime`` package, NO pip, NO venv. Because a native
shared library has no Python version, this makes the automated ONNX detector
work on ANY CPython, including interpreters where onnxruntime publishes no
wheel (e.g. Python 3.15 on Fedora 45 — upstream has no cp315 wheel and no
sdist, so ``pip install onnxruntime`` can never succeed there).

Only what the RT-DETR detector needs is bound: create a CPU session from a
model file, run it, and read float tensors back. The session exposes
onnxruntime's ``run(output_names, feeds)`` contract so
``pipeline/birdid.py``'s OnnxDetector needs no branch for the backend.

The OrtApi struct is a FLAT TABLE of function pointers (verified against
onnxruntime_c_api.h @ v1.32.0 — it has no leading non-pointer member, so slot N
sits at byte offset N*sizeof(void*)). ``_SLOTS`` maps the handful of functions
we call to their exact table index; the struct is padded with placeholders for
the slots we do not use so every offset stays exact. Pinning ORT 1.32.0 keeps
this layout stable (the slot numbers are from that header, ORT_API_VERSION 32).
"""

import ctypes
import os
from ctypes import (CFUNCTYPE, POINTER, Structure, byref, cast, c_char_p,
                    c_int, c_int64, c_size_t, c_uint32, c_void_p)

import numpy as np

# --- pinned ONNX Runtime version + the C API version its header declares ---
ORT_VERSION = "1.32.0"
ORT_API_VERSION = 32

# OrtApi table slot -> function name (from onnxruntime_c_api.h @ v1.32.0).
_SLOTS = {
    "CreateStatus": 0,
    "GetErrorCode": 1,
    "GetErrorMessage": 2,
    "CreateEnv": 3,
    "CreateSession": 7,
    "Run": 9,
    "CreateSessionOptions": 10,
    "SessionGetInputCount": 30,
    "SessionGetOutputCount": 31,
    "SessionGetInputName": 36,
    "SessionGetOutputName": 37,
    "CreateTensorWithDataAsOrtValue": 49,
    "GetTensorMutableData": 51,
    "GetTensorElementType": 60,
    "GetDimensionsCount": 61,
    "GetDimensions": 62,
    "GetTensorTypeAndShape": 65,
    "CreateCpuMemoryInfo": 69,
    "GetAllocatorWithDefaultOptions": 78,
    "ReleaseEnv": 92,
    "ReleaseMemoryInfo": 94,
    "ReleaseSession": 95,
    "ReleaseValue": 96,
    "ReleaseRunOptions": 97,
    "ReleaseTensorTypeAndShapeInfo": 99,
    "ReleaseSessionOptions": 100,
    "ReleaseAllocator": 132,
}
_MAX_SLOT = max(_SLOTS.values())
_NAME_BY_SLOT = {}
for _nm, _sl in _SLOTS.items():
    _NAME_BY_SLOT.setdefault(_sl, _nm)


class _OrtApi(Structure):
    """OrtApi as a flat table of function-pointer slots (all c_void_p)."""


_OrtApi._fields_ = [
    (_NAME_BY_SLOT.get(sl, f"_pad{sl}"), c_void_p) for sl in range(_MAX_SLOT + 1)
]


class _OrtApiBase(Structure):
    """OrtApiBase: { const OrtApi* (*GetApi)(uint32_t version); ... } — the
    GetApi entry point is the FIRST member, at byte offset 0."""

    _fields_ = [("GetApi", c_void_p), ("ReleaseApi", c_void_p)]


class _OrtAllocator(Structure):
    """OrtAllocator (the first three function members are all we need to free a
    name string): uint32 version @0, padding, Alloc @8, Free @16, Info @24."""

    _fields_ = [
        ("version", c_uint32),
        ("_pad", c_uint32),
        ("Alloc", c_void_p),
        ("Free", c_void_p),
        ("Info", c_void_p),
    ]


# ONNXTensorElementDataType (only the numeric ones the detector could see).
_ELEM_DTYPE = {
    1: np.float32,   # FLOAT
    2: np.uint8,     # UINT8
    3: np.int8,      # INT8
    4: np.uint16,    # UINT16
    5: np.int16,     # INT16
    6: np.int32,     # INT32
    7: np.int64,     # INT64
    9: np.bool_,     # BOOL
    10: np.float16,  # FLOAT16
    11: np.float64,  # DOUBLE
    12: np.uint32,   # UINT32
    13: np.uint64,   # UINT64
}
_FLOAT = 1                      # ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT
_ORT_ARENA_ALLOCATOR = 1        # OrtAllocatorType
# OrtMemTypeCPU is an alias of OrtMemTypeCPUOutput = -1 (NOT 0, which is
# OrtMemTypeDefault) — from the C header's OrtMemType enum.
_ORT_MEM_TYPE_CPU = -1
_ORT_LOGGING_LEVEL_WARNING = 2  # OrtLoggingLevel


class NativeOnnxError(Exception):
    """A non-null OrtStatus from the native ONNX Runtime C API."""


def _bind(api, name, restype, argtypes):
    """Wrap one OrtApi slot as a typed ctypes function pointer."""
    fp = getattr(api, name, None)
    if not fp:
        raise NativeOnnxError(f"OrtApi slot {_SLOTS.get(name)} ({name}) is NULL")
    return CFUNCTYPE(restype, *argtypes)(fp)


class NativeRuntime:
    """A loaded libonnxruntime.so with its OrtApi table bound.

    One instance can create any number of sessions. The library is kept alive
    for the instance's lifetime (ctypes CDLL holds the handle).
    """

    def __init__(self, lib_path):
        self._lib = ctypes.CDLL(str(lib_path))
        self._lib.OrtGetApiBase.restype = c_void_p
        self._lib.OrtGetApiBase.argtypes = []
        base = self._lib.OrtGetApiBase()
        if not base:
            raise NativeOnnxError("OrtGetApiBase() returned NULL")
        base_api = cast(base, POINTER(_OrtApiBase)).contents
        get_api = CFUNCTYPE(c_void_p, c_uint32)(base_api.GetApi)
        api_ptr = get_api(ORT_API_VERSION)
        if not api_ptr:
            raise NativeOnnxError(
                f"OrtApiBase.GetApi({ORT_API_VERSION}) returned NULL (the "
                f"pinned ONNX Runtime {ORT_VERSION} should support it)")
        self._api = cast(api_ptr, POINTER(_OrtApi)).contents
        # sanity-check the handful we actually use (a NULL here means a wrong
        # slot layout, caught loudly rather than as a segfault later)
        for name in ("CreateEnv", "CreateSession", "Run",
                     "CreateTensorWithDataAsOrtValue", "GetTensorMutableData",
                     "CreateCpuMemoryInfo"):
            if not getattr(self._api, name):
                raise NativeOnnxError(f"OrtApi.{name} is NULL (bad slot layout?)")

    # -- session -------------------------------------------------------------

    def create_session(self, model_path):
        """Create a CPU session over the model file. Returns NativeOnnxSession."""
        return NativeOnnxSession(self, os.fsencode(model_path))


class NativeOnnxSession:
    """A minimal onnxruntime-compatible session over the native ORT C API.

    Exposes exactly what the detector uses:
      ``session.run(None, {"pixel_values": ndarray}) -> list[ndarray]``
    (outputs in the model's declared order — the same contract as
    ``onnxruntime.InferenceSession.run(None, feeds)``).
    """

    def __init__(self, runtime: NativeRuntime, model_path_b: bytes):
        self._rt = runtime
        api = runtime._api
        self._f = {
            "CreateEnv": _bind(api, "CreateEnv", c_void_p,
                               [c_int, c_char_p, POINTER(c_void_p)]),
            "ReleaseEnv": _bind(api, "ReleaseEnv", None, [c_void_p]),
            "CreateSessionOptions": _bind(api, "CreateSessionOptions", c_void_p,
                                          [POINTER(c_void_p)]),
            "ReleaseSessionOptions": _bind(api, "ReleaseSessionOptions", None,
                                           [c_void_p]),
            "CreateSession": _bind(api, "CreateSession", c_void_p,
                                   [c_void_p, c_char_p, c_void_p,
                                    POINTER(c_void_p)]),
            "ReleaseSession": _bind(api, "ReleaseSession", None, [c_void_p]),
            "GetAllocatorWithDefaultOptions": _bind(
                api, "GetAllocatorWithDefaultOptions", c_void_p,
                [POINTER(c_void_p)]),
            "ReleaseAllocator": _bind(api, "ReleaseAllocator", None, [c_void_p]),
            "SessionGetInputCount": _bind(api, "SessionGetInputCount", c_void_p,
                                          [c_void_p, POINTER(c_size_t)]),
            "SessionGetOutputCount": _bind(api, "SessionGetOutputCount",
                                           c_void_p,
                                           [c_void_p, POINTER(c_size_t)]),
            "SessionGetInputName": _bind(api, "SessionGetInputName", c_void_p,
                                         [c_void_p, c_size_t, c_void_p,
                                          POINTER(c_char_p)]),
            "SessionGetOutputName": _bind(api, "SessionGetOutputName", c_void_p,
                                          [c_void_p, c_size_t, c_void_p,
                                           POINTER(c_char_p)]),
            "CreateCpuMemoryInfo": _bind(api, "CreateCpuMemoryInfo", c_void_p,
                                         [c_int, c_int, POINTER(c_void_p)]),
            "ReleaseMemoryInfo": _bind(api, "ReleaseMemoryInfo", None,
                                       [c_void_p]),
            "CreateTensorWithDataAsOrtValue": _bind(
                api, "CreateTensorWithDataAsOrtValue", c_void_p,
                [c_void_p, c_void_p, c_size_t, POINTER(c_int64), c_size_t,
                 c_int, POINTER(c_void_p)]),
            "GetTensorMutableData": _bind(api, "GetTensorMutableData", c_void_p,
                                          [c_void_p, POINTER(c_void_p)]),
            "GetTensorTypeAndShape": _bind(api, "GetTensorTypeAndShape",
                                           c_void_p,
                                           [c_void_p, POINTER(c_void_p)]),
            "ReleaseTensorTypeAndShapeInfo": _bind(
                api, "ReleaseTensorTypeAndShapeInfo", None, [c_void_p]),
            "GetTensorElementType": _bind(api, "GetTensorElementType", c_void_p,
                                          [c_void_p, POINTER(c_int)]),
            "GetDimensionsCount": _bind(api, "GetDimensionsCount", c_void_p,
                                        [c_void_p, POINTER(c_size_t)]),
            "GetDimensions": _bind(api, "GetDimensions", c_void_p,
                                   [c_void_p, POINTER(c_int64), c_size_t]),
            "Run": _bind(api, "Run", c_void_p,
                         [c_void_p, c_void_p, POINTER(c_char_p),
                          POINTER(c_void_p), c_size_t, POINTER(c_char_p),
                          c_size_t, POINTER(c_void_p)]),
            "GetErrorCode": _bind(api, "GetErrorCode", c_int, [c_void_p]),
            "GetErrorMessage": _bind(api, "GetErrorMessage", c_char_p,
                                     [c_void_p]),
            "ReleaseValue": _bind(api, "ReleaseValue", None, [c_void_p]),
        }
        self._env = self._sess_opts = self._sess = self._alloc = None
        self._mem = None
        try:
            self._create(model_path_b)
        except Exception:
            self.close()
            raise

    # -- setup ---------------------------------------------------------------

    def _check(self, status):
        if status:
            code = self._f["GetErrorCode"](status)
            msg = self._f["GetErrorMessage"](status) or b"unknown error"
            raise NativeOnnxError(
                f"ONNX Runtime error {code}: {msg.decode('utf-8', 'replace')}")

    def _create(self, model_path_b):
        env = c_void_p()
        self._check(self._f["CreateEnv"](_ORT_LOGGING_LEVEL_WARNING,
                                         b"birdid", byref(env)))
        self._env = env
        opts = c_void_p()
        self._check(self._f["CreateSessionOptions"](byref(opts)))
        self._sess_opts = opts
        sess = c_void_p()
        self._check(self._f["CreateSession"](env, model_path_b, opts,
                                             byref(sess)))
        self._sess = sess

        alloc = c_void_p()
        self._check(self._f["GetAllocatorWithDefaultOptions"](byref(alloc)))
        self._alloc = alloc

        n_in = c_size_t()
        self._check(self._f["SessionGetInputCount"](sess, byref(n_in)))
        self._input_names = [
            self._session_name("SessionGetInputName", sess, i)
            for i in range(n_in.value)
        ]
        n_out = c_size_t()
        self._check(self._f["SessionGetOutputCount"](sess, byref(n_out)))
        self._output_names = [
            self._session_name("SessionGetOutputName", sess, i)
            for i in range(n_out.value)
        ]

    def _session_name(self, fn_name, sess, index):
        """Fetch one session input/output name and copy it out of ORT memory.

        The returned string is allocated by the passed allocator and must be
        freed with it (header: "allocated using `allocator`. Must be freed
        using `allocator`"). Free the RAW pointer (cast(nm, c_void_p)), never
        ``nm.value`` — that is a Python bytes COPY, and freeing Python heap
        memory would abort glibc."""
        nm = c_char_p()
        self._check(self._f[fn_name](sess, index, self._alloc, byref(nm)))
        try:
            value = nm.value.decode("utf-8")
        finally:
            if nm.value:
                self._alloc_free(cast(nm, c_void_p))
        return value

    def _alloc_free(self, ptr):
        """Free a name string returned by the session through the default
        allocator (OrtAllocator::Free). Best-effort: a failure here must not
        break the run."""
        if not (self._alloc and ptr):
            return
        try:
            a = cast(self._alloc, POINTER(_OrtAllocator)).contents
            CFUNCTYPE(None, c_void_p, c_void_p)(a.Free)(self._alloc, ptr)
        except Exception:      # noqa: BLE001
            pass

    # -- inference -----------------------------------------------------------

    def run(self, output_names, feeds):
        """Infer. ``output_names`` may be None (return ALL outputs, in the
        model's declared order — what OnnxDetector uses) or a list of names.
        ``feeds`` maps input name -> numpy array. Returns a list of numpy
        arrays (fresh copies; safe after the session/values are released).

        NOTE: the C API OrtApi::Run does NOT accept NULL output names — it
        errors with "At least one output should be requested." So even the
        "all outputs" case passes the model's declared output names
        explicitly (the C++ API that the Python package drives does accept an
        empty list, but this C-level driver must name them)."""
        mem = c_void_p()
        self._check(self._f["CreateCpuMemoryInfo"](_ORT_ARENA_ALLOCATOR,
                                                   _ORT_MEM_TYPE_CPU,
                                                   byref(mem)))
        self._mem = mem
        try:
            return self._run(mem, output_names, feeds)
        finally:
            self._ReleaseMemoryInfo(mem)
            self._mem = None

    def _run(self, mem, output_names, feeds):
        in_names = list(self._input_names)
        in_vals = (c_void_p * len(in_names))()
        try:
            for i, name in enumerate(in_names):
                arr = feeds[name]
                if not arr.flags["C_CONTIGUOUS"]:
                    arr = np.ascontiguousarray(arr)
                if arr.dtype != np.float32:
                    arr = np.asarray(arr, dtype=np.float32)
                shape = (c_int64 * arr.ndim)(*arr.shape)
                val = c_void_p()
                self._check(self._f["CreateTensorWithDataAsOrtValue"](
                    mem, arr.ctypes.data_as(c_void_p), arr.nbytes, shape,
                    arr.ndim, _FLOAT, byref(val)))
                in_vals[i] = val
        except Exception:
            for v in in_vals:
                if v:
                    self._ReleaseValue(v)
            raise

        if output_names is None:
            names = list(self._output_names)
        else:
            names = list(output_names)
        out_names_c = (c_char_p * len(names))(*(n.encode() for n in names))
        out_count = len(names)
        out_vals = (c_void_p * out_count)()

        in_names_c = (c_char_p * len(in_names))(*(n.encode() for n in in_names))
        status = self._f["Run"](self._sess, None, in_names_c, in_vals,
                                len(in_vals), out_names_c, out_count, out_vals)
        for v in in_vals:
            if v:
                self._ReleaseValue(v)      # Run consumed the input tensors
        if status:
            self._check(status)
        try:
            results = []
            for v in out_vals:
                results.append(self._tensor_to_numpy(v))
            return results
        finally:
            for v in out_vals:
                if v:
                    self._ReleaseValue(v)

    def _tensor_to_numpy(self, val):
        info = c_void_p()
        self._check(self._f["GetTensorTypeAndShape"](val, byref(info)))
        try:
            elem_type = c_int()
            self._check(self._f["GetTensorElementType"](info, byref(elem_type)))
            dtype = _ELEM_DTYPE.get(elem_type.value)
            if dtype is None:
                raise NativeOnnxError(
                    f"output tensor element type {elem_type.value} is not "
                    f"supported by the native driver")
            nd = c_size_t()
            self._check(self._f["GetDimensionsCount"](info, byref(nd)))
            dims = (c_int64 * nd.value)()
            self._check(self._f["GetDimensions"](info, dims, nd.value))
            shape = tuple(int(dims[i]) for i in range(nd.value))
            count = 1
            for d in shape:
                count *= d
            ptr = c_void_p()
            self._check(self._f["GetTensorMutableData"](val, byref(ptr)))
            ctype = np.ctypeslib.as_ctypes_type(dtype)
            arr = np.ctypeslib.as_array((ctype * count).from_address(ptr.value))
            arr = arr.reshape(shape)
            return np.array(arr, copy=True)   # copy: released right after
        finally:
            self._f["ReleaseTensorTypeAndShapeInfo"](info)

    # -- teardown ------------------------------------------------------------

    def _ReleaseValue(self, val):
        if val:
            self._f["ReleaseValue"](val)

    def _ReleaseMemoryInfo(self, mem):
        if mem:
            self._f["ReleaseMemoryInfo"](mem)

    def close(self):
        for name, handle in (("ReleaseSession", "_sess"),
                             ("ReleaseSessionOptions", "_sess_opts"),
                             ("ReleaseEnv", "_env")):
            h = getattr(self, handle, None)
            if h:
                self._f[name](h)
                setattr(self, handle, None)
        # NOTE: the default allocator (GetAllocatorWithDefaultOptions) is a
        # shared singleton — the C++ API wraps it as Unowned and it must NOT
        # be released. Releasing it corrupts the heap (free(): invalid size).
        self._mem = None

    def __del__(self):
        try:
            self.close()
        except Exception:      # noqa: BLE001 - teardown must never raise
            pass
