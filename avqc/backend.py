"""Array backend selection: torch (GPU-capable) with numpy fallback.

The acoustic path must run with **zero LLM tokens and no pretrained models**;
that is what makes it usable for large-scale filtering.  Heavy matrix work
(STFT, Welch PSD, onset flux) can run on CUDA/MPS through torch when the user
asks for it; decoding stays on ffmpeg/CPU.  Without torch installed everything
falls back to numpy/scipy with identical results.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

try:  # torch is optional and must never be required for the acoustic path
    import torch  # type: ignore

    _TORCH_ERROR: Optional[str] = None
except Exception as exc:  # pragma: no cover - depends on the environment
    torch = None  # type: ignore
    _TORCH_ERROR = str(exc)


def torch_available() -> bool:
    return torch is not None


def torch_error() -> Optional[str]:
    return _TORCH_ERROR


def resolve_device(device: str = "auto") -> str:
    """Resolve ``auto`` to cuda > mps > cpu (only if torch is usable)."""
    if torch is None:
        return "cpu"
    if device in (None, "", "auto"):
        if torch.cuda.is_available():
            return "cuda"
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            return "mps"
        return "cpu"
    return str(device)


def use_torch(backend: str = "auto") -> bool:
    if backend == "numpy":
        return False
    if backend == "torch":
        return torch is not None
    return torch is not None


def _as_tensor(x: np.ndarray, device: str):
    return torch.as_tensor(np.asarray(x, dtype=np.float32), device=resolve_device(device))


def stft_magnitude(
    x: np.ndarray,
    n_fft: int,
    hop: int,
    backend: str = "auto",
    device: str = "cpu",
    center: bool = False,
) -> np.ndarray:
    """Magnitude STFT, shape ``(frames, bins)``.

    ``center=False`` keeps frame ``t`` aligned to sample ``t*hop`` so that
    onset times do not acquire a half-window bias.  The numpy path is the
    reference; the torch path is used for GPU batches.
    """
    x = np.asarray(x, dtype=np.float64)
    if x.size < n_fft:
        x = np.pad(x, (0, n_fft - x.size))
    if use_torch(backend):
        t = torch.as_tensor(x, dtype=torch.float32, device=resolve_device(device))
        window = torch.hann_window(n_fft, device=t.device)
        frames = t.unfold(0, n_fft, hop) * window
        spec = torch.fft.rfft(frames, dim=-1).abs()
        return spec.detach().cpu().numpy().astype(np.float64)
    n_frames = 1 + (x.size - n_fft) // hop
    idx = np.arange(n_fft)[None, :] + hop * np.arange(n_frames)[:, None]
    frames = x[idx] * np.hanning(n_fft)[None, :]
    return np.abs(np.fft.rfft(frames, axis=1))


def welch_psd(
    x: np.ndarray,
    nperseg: int,
    backend: str = "auto",
    device: str = "cpu",
) -> np.ndarray:
    """One-sided Welch PSD with scipy's ``scaling='spectrum'`` convention.

    Returns a 1-D array of length ``nperseg//2 + 1``; the numpy path calls
    ``scipy.signal.welch`` so both paths are directly comparable.
    """
    x = np.asarray(x, dtype=np.float64)
    nperseg = int(min(nperseg, x.size))
    if nperseg < 8:
        raise ValueError("signal too short for a PSD estimate")
    if use_torch(backend):
        t = torch.as_tensor(x, dtype=torch.float32, device=resolve_device(device))
        window = torch.hann_window(nperseg, device=t.device)
        hop = nperseg // 2
        frames = t.unfold(0, nperseg, hop) * window
        spec = torch.fft.rfft(frames, dim=-1)
        power = spec.abs() ** 2 / float(window.sum().item() ** 2)
        power[:, 1:] *= 2.0
        if nperseg % 2 == 0:
            power[:, -1] /= 2.0
        return power.mean(dim=0).detach().cpu().numpy().astype(np.float64)
    from scipy.signal import welch

    _, psd = welch(
        x,
        window="hann",
        nperseg=nperseg,
        noverlap=nperseg // 2,
        detrend=False,
        scaling="spectrum",
    )
    return psd.astype(np.float64)
