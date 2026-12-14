"""Turn stored simulation states into a video (MP4, or GIF as a fallback).

The video is a sequence of frames, one picture per stored time. Matplotlib's
FuncAnimation calls update(k) for every frame k, which swaps in the data of
frame k; a "writer" then encodes the pictures into a video file:

    FFMpegWriter -> .mp4  (small, sharp; needs the ffmpeg program)
    PillowWriter -> .gif  (needs nothing extra; larger file)
"""

from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import animation
from matplotlib.collections import LineCollection
from matplotlib.tri import Triangulation


def _find_ffmpeg() -> bool:
    """Make ffmpeg available to matplotlib if possible; True if it is."""
    if animation.writers.is_available("ffmpeg"):
        return True
    try:  # pip install imageio-ffmpeg ships its own ffmpeg program
        import imageio_ffmpeg

        matplotlib.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
        return animation.writers.is_available("ffmpeg")
    except ImportError:
        return False


def save_fraction_video(
    mesh,
    frames,
    output_path,
    field: str = "I",
    duration_s: float = 10.0,
    title: str = "Infected fraction",
    epicenters=(),
    dpi: int = 150,
):
    """Animate one compartment fraction, e.g. I / (S + I + R), over time.

    frames:     list of (t, S, I, R) with nodal values, in time order.
    field:      "S", "I" or "R".
    duration_s: length of the video in seconds; the frame rate follows from it.
    Returns the path actually written (.mp4, or .gif if ffmpeg is missing).
    """
    if len(frames) < 2:
        raise ValueError("Need at least two frames for a video.")
    index = {"S": 1, "I": 2, "R": 3}[field]

    times = np.array([frame[0] for frame in frames])
    values = []
    for frame in frames:
        total = frame[1] + frame[2] + frame[3]
        values.append(np.divide(frame[index], total, out=np.zeros_like(total), where=total > 1e-12))
    # One colour scale for the whole video (rounded up to 0.05), otherwise colours jump.
    vmax = max(np.ceil(max(float(v.max()) for v in values) * 20.0) / 20.0, 0.05)
    cmap = {"S": "viridis", "I": "magma", "R": "cividis"}[field]

    triangulation = Triangulation(mesh.p[0], mesh.p[1], mesh.t.T)
    boundary = mesh.p[:, mesh.facets[:, mesh.boundary_facets()]].transpose(2, 1, 0)

    fig, ax = plt.subplots(figsize=(6.4, 5.2), constrained_layout=True)
    # Gouraud shading interpolates linearly inside each triangle: exactly the P1 solution.
    image = ax.tripcolor(triangulation, values[0], shading="gouraud", cmap=cmap, vmin=0.0, vmax=vmax)
    ax.add_collection(LineCollection(boundary, colors="black", linewidths=0.8))
    epicenters = np.asarray(epicenters, dtype=float).reshape(-1, 2)
    if len(epicenters):
        ax.scatter(epicenters[:, 0], epicenters[:, 1], s=28, c="#8e24aa",
                   edgecolors="white", linewidths=0.8, zorder=4)
    ax.set_aspect("equal")
    ax.set_axis_off()
    fig.colorbar(image, ax=ax, shrink=0.8, label=f"{field} / (S + I + R)")
    heading = ax.set_title(f"{title},  t = {times[0]:.2f}")

    def update(k):
        image.set_array(values[k])          # new nodal values, same mesh
        heading.set_text(f"{title},  t = {times[k]:.2f}")
        return image, heading

    fps = max(1, round(len(frames) / duration_s))
    movie = animation.FuncAnimation(fig, update, frames=len(frames), blit=False)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if _find_ffmpeg():
        output_path = output_path.with_suffix(".mp4")
        writer = animation.FFMpegWriter(fps=fps, bitrate=2000)
    else:
        output_path = output_path.with_suffix(".gif")
        writer = animation.PillowWriter(fps=fps)
        print("ffmpeg not found: writing a GIF instead (pip install imageio-ffmpeg for MP4).")
    movie.save(output_path, writer=writer, dpi=dpi)
    plt.close(fig)
    print(f"Saved {len(frames)}-frame video ({fps} fps) to {output_path}")
    return output_path