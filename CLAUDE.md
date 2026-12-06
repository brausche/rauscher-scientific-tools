# rauscher-scientific-tools (rstools)

High-performance processing tools for HxRG astronomical detectors (e.g. Roman, JWST),
by Rauscher Scientific LLC. Package source is in `src/rstools/`, tests in `tests/`.

## GPU / CPU convention (applies to every Rauscher Scientific package)

- **Work follows the data.** A function runs on the GPU when given a CuPy array and on
  the CPU when given a NumPy array, and returns its result on the same device.
  Never move data between devices inside a function unless that is its purpose.
- **Get the array module from the input:** `xp = get_backend(x)`. For `ndimage`
  routines use `get_ndimage(x)`. Do not `import cupy` in feature modules; all GPU
  detection lives in `_backend.py`.
- **CuPy is optional.** It is an install extra (`gpu-cuda12` / `gpu-cuda13`), never a
  required dependency. Code must import and run on a machine without CuPy or a GPU.
- **Objects that hold arrays** (like `Legendre`) take `like=D` to place their arrays on
  the data's device, and offer `match(D)` to move them.
- `RSTOOLS_FORCE_CPU=1` disables the GPU at import time.
- Other packages (e.g. rauscher-scientific-irs2) import these helpers from `rstools`
  rather than copying `_backend.py`.

## Numerical conventions

- Pipelines run in **float32**. Avoid accidental float64 upcasts: cast constants to the
  input dtype (`xp.array(c, dtype=dtype)`) before mixing them with arrays.
- Integer input is promoted to float32 before filtering or fitting.
- Robust statistics: use `mad` / `rmean` from `rstools.stats`. Exclude bad or masked
  samples by setting them to NaN and passing `ignore_nan=True`; never fill them with
  zeros before computing a median or MAD.
- `mad` subsamples above `max_samples` (default 10000), and NumPy and CuPy random
  generators differ. Use `max_samples=None` when exact or CPU/GPU-identical results
  are needed.

## Detector data conventions

- Ramp cubes have shape `(nz, ny, nx)`; readout time series have shape
  `(nz, n_out, npix)` (see `to_timeseries` / `from_timeseries`).
- Name the number of readout outputs `n_out`, and output width `wout`.
- With alternating readout, odd-numbered outputs read right to left (`xslice`).
- `Legendre` treats the last reset frame as frame zero (`drop_first=1`).

## Code style

- NumPy-style docstrings with Parameters / Returns, and Notes where useful.
  Credit line for the Notes section: "Algorithm designed by Bernard J. Rauscher,
  Principal Scientist, Rauscher Scientific LLC. Implementation and documentation
  assisted by AI (Claude and Gemini)." The algorithms are the author's; AI assists
  only with coding and documentation.
- New public functions are imported in `__init__.py` and listed in `__all__`.
- The version lives only in `src/rstools/__init__.py` (`__version__`).
- Prefer adding a parameter with a deprecated alias over renaming a public argument
  outright (see `rowcor(nout=...)`).

## Testing

```bash
pip install -e ".[gpu-cuda12,test]"   # or ".[test]" on a machine without a GPU
pytest
```

- Every new function gets a correctness test using the `xp` fixture from
  `tests/conftest.py`, so it runs on the CPU and, when present, the GPU.
- Add a CPU/GPU agreement test in `tests/test_gpu_parity.py`.
- Use tolerances suited to float32 (`rtol` around 1e-6 or looser), not exact equality.
- Bug fixes get a regression test that fails on the old code.
- GPU tests run only on a machine with a CUDA GPU; say so when tests have only been
  run on the CPU.

## Development environment and workflow

- GPU testing happens on an AWS instance (Ubuntu, conda env `rsc-lab`, Python 3.12,
  CUDA driver 13.2, `cupy-cuda12x`).
- Make changes on a branch and open a pull request; do not push to `main`.
- When git steps are needed on the author's side, give the exact commands to type.
