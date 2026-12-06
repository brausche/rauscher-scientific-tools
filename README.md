# rauscher-scientific-tools
High-performance astronomical detector processing tools by Rauscher Scientific LLC

## Installation

```bash
pip install rauscher-scientific-tools                # CPU only
pip install "rauscher-scientific-tools[gpu-cuda12]"  # with GPU support, CUDA 12
pip install "rauscher-scientific-tools[gpu-cuda13]"  # with GPU support, CUDA 13
```

## GPU / CPU convention

Every function runs on the device that holds its input: CuPy arrays are
processed on the GPU, NumPy arrays on the CPU. Move data with `rstools.to_gpu`
and `rstools.to_cpu`; `rstools.HAS_GPU` reports whether a GPU was found.
For `Legendre`, pass `like=D` so its matrices sit on the same device as the data.

Set `RSTOOLS_FORCE_CPU=1` before importing to disable the GPU even when one is
available.

## Testing

```bash
pip install -e ".[test]"
pytest
```

GPU tests, including CPU/GPU agreement checks, run only on machines with a CUDA GPU.
