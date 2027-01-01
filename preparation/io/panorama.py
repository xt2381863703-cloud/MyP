import numpy as np


def write_png(stream, data):
    from matplotlib import colormaps
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    ranges = data["range_m"]
    raw_amplitude = data["rf_amplitude"]
    amplitude = np.where(np.isfinite(raw_amplitude), raw_amplitude, 0)
    strongest = amplitude.argmax(axis=-1, keepdims=True)
    peak = np.take_along_axis(amplitude, strongest, axis=-1)[..., 0]
    depth = np.ma.array(ranges[strongest[..., 0]], mask=peak <= 0)

    fig = Figure(figsize=(12, 2.6))
    FigureCanvasAgg(fig)
    panorama = fig.add_axes((0, 0, 1, 1))
    panorama.set_axis_off()
    panorama.imshow(
        depth.T, origin="lower", aspect="auto", interpolation="nearest",
        cmap=colormaps["magma_r"].with_extremes(bad="black"), vmin=ranges[0], vmax=ranges[-1],
    )
    fig.savefig(stream, format="png", dpi=150)
