# ---------------------------------------------------------------------------
# Test helpers (build.py inserts this cell at the top of every chapter)
#
# The tests in this book check VALUES and BEHAVIOUR, not coding style. Any
# correct implementation should pass: torch tensors, NumPy arrays, Python
# lists / tuples / numbers, float32 or float64, loops or vectorised code.
#   assert_close(actual, expected, rtol=None, atol=None)  values within tolerance
#   is_close(actual, expected, ...)                       same check, returns bool
#   same_values(actual, expected)                         exact equality of values
#   assert_shape(x, shape)                                shape check (any array type)
# Tolerances default to the least precise floating dtype involved, so a float32
# implementation is never failed against a float64 reference for rounding alone.
# ---------------------------------------------------------------------------
import numpy as _np
import torch as _torch

# Start every chapter from PyTorch's default dtype, even if an earlier chapter changed it
# in the same Python process (each notebook normally runs in its own kernel).
_torch.set_default_dtype(_torch.float32)

_TOL = {  # (rtol, atol)
    "float16": (2e-3, 2e-3), "bfloat16": (2e-2, 2e-2),
    "float32": (2e-5, 2e-5), "float64": (1e-7, 1e-7),
}


def _to_numpy(x):
    """Return (ndarray, dtype-name) for tensors, arrays, numbers and (nested) lists."""
    if _torch.is_tensor(x):
        name = str(x.dtype).replace("torch.", "")
        t = x.detach().cpu()
        if t.dtype in (_torch.bfloat16, _torch.float16):
            t = t.float()
        if t.is_complex():
            raise TypeError("complex tensors are not supported by assert_close")
        return t.numpy(), name
    if isinstance(x, _np.ndarray):
        return x, str(x.dtype)
    if isinstance(x, (bool, _np.bool_)):
        return _np.asarray(x), "bool"
    if isinstance(x, (int, _np.integer)):
        return _np.asarray(x), "int64"
    if isinstance(x, (float, _np.floating)):
        return _np.asarray(x, dtype=_np.float64), "float64"
    if isinstance(x, (list, tuple)):
        arr = _np.asarray([_to_numpy(v)[0] for v in x])
        return arr, str(arr.dtype)
    arr = _np.asarray(x)
    return arr, str(arr.dtype)


def _is_container(x):
    return isinstance(x, (list, tuple, dict))


def _nested(x):
    """True if x is a container whose items are not all plain numbers (e.g. a tuple of tensors)."""
    if isinstance(x, dict):
        return True
    if isinstance(x, (list, tuple)):
        return any(_torch.is_tensor(v) or isinstance(v, (_np.ndarray, list, tuple, dict)) for v in x)
    return False


def _default_tol(*dtypes):
    rtol, atol = 0.0, 0.0
    for name in dtypes:
        if name in _TOL:
            r, a = _TOL[name]
            rtol, atol = max(rtol, r), max(atol, a)
    return rtol, atol


def _compare(actual, expected, rtol, atol, equal_nan, path, exact=False):
    """Return None if OK, else an error message."""
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or set(actual) != set(expected):
            return f"{path}: expected a dict with keys {sorted(expected)}, got {type(actual).__name__}"
        for k in expected:
            err = _compare(actual[k], expected[k], rtol, atol, equal_nan, f"{path}[{k!r}]", exact)
            if err:
                return err
        return None
    if _nested(expected) and isinstance(actual, (list, tuple)):
        if len(actual) != len(expected):
            return f"{path}: expected {len(expected)} items, got {len(actual)}"
        for i, (a, e) in enumerate(zip(actual, expected)):
            err = _compare(a, e, rtol, atol, equal_nan, f"{path}[{i}]", exact)
            if err:
                return err
        return None

    a, adt = _to_numpy(actual)
    e, edt = _to_numpy(expected)
    if a.shape != e.shape:
        # tolerate harmless shape differences: scalar vs (1,), or extra size-1 dims
        if a.size == e.size and _np.squeeze(a).shape == _np.squeeze(e).shape:
            a = a.reshape(e.shape)
        else:
            return f"{path}: shape mismatch, got {a.shape}, expected {e.shape}"
    if a.size == 0:
        return None
    a_num = _np.issubdtype(a.dtype, _np.number) or a.dtype == _np.bool_
    e_num = _np.issubdtype(e.dtype, _np.number) or e.dtype == _np.bool_
    if not (a_num and e_num):
        return None if _np.array_equal(a, e) else f"{path}: values differ: got {a!r}, expected {e!r}"
    floating = _np.issubdtype(a.dtype, _np.floating) or _np.issubdtype(e.dtype, _np.floating)
    a64, e64 = a.astype(_np.float64), e.astype(_np.float64)
    if not floating or exact:
        bad = ~((a64 == e64) | (_np.isnan(a64) & _np.isnan(e64)))
        if not bad.any():
            return None
        i = _np.unravel_index(_np.argmax(bad), bad.shape) if bad.ndim else ()
        return f"{path}: {int(bad.sum())} of {bad.size} values differ (first at index {tuple(int(j) for j in i)}: got {float(a64[i])}, expected {float(e64[i])})"
    r0, a0 = _default_tol(adt, edt)
    if r0 == 0 and a0 == 0:
        r0, a0 = _TOL["float64"]
    rtol = r0 if rtol is None else max(rtol, r0 if adt in ("float16", "bfloat16", "float32") else 0.0)
    atol = a0 if atol is None else max(atol, a0 if adt in ("float16", "bfloat16", "float32") else 0.0)
    ok = _np.isclose(a64, e64, rtol=rtol, atol=atol, equal_nan=equal_nan)
    if ok.all():
        return None
    diff = _np.where(_np.isnan(a64) | _np.isnan(e64), _np.inf, _np.abs(a64 - e64))
    diff = _np.where(ok, 0.0, diff)
    i = _np.unravel_index(_np.argmax(diff), diff.shape) if diff.ndim else ()
    idx = tuple(int(j) for j in i)
    return (f"{path}: {int((~ok).sum())} of {ok.size} values not close "
            f"(worst at index {idx}: got {float(a64[i])!r}, expected {float(e64[i])!r}, abs diff {diff[i]:.3g}; rtol={rtol:g}, atol={atol:g})")


def assert_close(actual, expected, rtol=None, atol=None, equal_nan=True, msg=None, **_ignored):
    """Assert that values match within tolerance. Accepts tensors, arrays, numbers and nested
    lists/tuples/dicts of them; dtype, device and container type are ignored."""
    err = _compare(actual, expected, rtol, atol, equal_nan, "value")
    if err:
        raise AssertionError(f"{msg}: {err}" if msg else err)


def is_close(actual, expected, rtol=None, atol=None, equal_nan=True, **_ignored):
    """Boolean version of assert_close (for use inside `assert ...`)."""
    return _compare(actual, expected, rtol, atol, equal_nan, "value") is None


def same_values(actual, expected):
    """Exact equality of values (dtype / container type ignored)."""
    return _compare(actual, expected, 0.0, 0.0, True, "value", exact=True) is None


def assert_shape(x, shape, msg=None):
    got = tuple(x.shape) if hasattr(x, "shape") else _np.shape(x)
    if tuple(got) != tuple(shape):
        raise AssertionError(f"{msg + ': ' if msg else ''}shape {tuple(got)}, expected {tuple(shape)}")
