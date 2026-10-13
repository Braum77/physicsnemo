"""Minimal pure-PyTorch stand-in for ``torch_scatter``.

PhysicsNeMo's MeshGraphNet calls ``torch_scatter.scatter`` to aggregate
edge messages onto nodes (FIGConvUNet imports ``segment_csr``). There is no prebuilt ``torch_scatter`` wheel for the
PyTorch version used here (2.14 + CUDA 13.0), and building it needs nvcc + MSVC.
This shim implements ``scatter`` with ``Tensor.scatter_reduce_`` (native CUDA
kernels), which gives the same results for the reductions MeshGraphNet uses.

Install into the venv (only this package is installed, nothing is downloaded):
    pip install -e third_party/torch_scatter_shim
Remove with:
    pip uninstall torch_scatter
"""

import torch

__version__ = "2.1.2"

_REDUCE = {"sum": "sum", "add": "sum", "mean": "mean", "max": "amax", "min": "amin", "mul": "prod"}


def _broadcast(index: torch.Tensor, src: torch.Tensor, dim: int) -> torch.Tensor:
    """Expand a 1-D index along ``dim`` to the shape of ``src`` (torch_scatter semantics)."""
    dim = dim if dim >= 0 else src.dim() + dim
    if index.dim() == 1:
        shape = [1] * src.dim()
        shape[dim] = -1
        index = index.view(shape)
    return index.expand_as(src)


def scatter(src: torch.Tensor, index: torch.Tensor, dim: int = -1, out=None,
            dim_size=None, reduce: str = "sum") -> torch.Tensor:
    if reduce not in _REDUCE:
        raise ValueError(f"unsupported reduce '{reduce}'")
    dim = dim if dim >= 0 else src.dim() + dim
    index = _broadcast(index.long(), src, dim)
    if out is None:
        size = list(src.shape)
        size[dim] = dim_size if dim_size is not None else (int(index.max()) + 1 if index.numel() else 0)
        out = src.new_zeros(size)
    # include_self=False: empty targets stay 0, as in torch_scatter
    return out.scatter_reduce_(dim, index, src, reduce=_REDUCE[reduce], include_self=False)


def segment_csr(src: torch.Tensor, indptr: torch.Tensor, out=None, reduce: str = "sum") -> torch.Tensor:
    """Reduce contiguous segments of ``src`` given CSR offsets ``indptr`` (1-D, along dim 0)."""
    lengths = (indptr[1:] - indptr[:-1]).long()
    index = torch.repeat_interleave(torch.arange(len(lengths), device=src.device), lengths)
    dim = indptr.dim() - 1
    return scatter(src, index, dim=dim, out=out, dim_size=len(lengths), reduce=reduce)


def scatter_sum(src, index, dim=-1, out=None, dim_size=None):
    return scatter(src, index, dim, out, dim_size, "sum")


def scatter_mean(src, index, dim=-1, out=None, dim_size=None):
    return scatter(src, index, dim, out, dim_size, "mean")


def scatter_max(src, index, dim=-1, out=None, dim_size=None):
    return scatter(src, index, dim, out, dim_size, "max")
