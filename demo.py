"""Plot the wind response of the 30 mm cylinder on a 267 mm beam."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from cylinder_data import DIAMETERS_MM, MASSES_G
from evaluate_design import evaluate_design
from fit_cylinder_mass import fit_cylinder_mass
from wind_weights import wind_weights


def main():
    a0, a1 = fit_cylinder_mass(DIAMETERS_MM, MASSES_G)
    speeds = 0.5 + 0.1 * np.arange(46)
    score, worst, power, motion = evaluate_design(
        30, 267, 2.46, a0, a1, speeds, wind_weights(speeds),
        tf=60, N=30000, measurement_start=40,
    )
    if not np.isfinite(score):
        raise RuntimeError("Non-finite simulation result")
    peak = np.argmax(power)
    print(f"Weighted power: {score:.3f} uW | Max displacement: {worst:.2f} mm")
    print(f"Peak mean power: {power[peak]:.2f} uW at {speeds[peak]:.1f} m/s")

    fig, axes = plt.subplots(2, 1, figsize=(10, 5.6), sharex=True)
    fig.subplots_adjust(left=0.11, right=0.96, top=0.80, bottom=0.13, hspace=0.28)
    fig.text(0.11, 0.91, "Wind response of a piezoelectric harvester",
             fontsize=19, weight="bold", color="#142d45")
    fig.text(0.11, 0.85, "30 mm cylinder   /   267 mm beam   /   2.46 MΩ load",
             fontsize=11, color="#50627a")
    for ax, values, label, color in [
        (axes[0], power, "Mean power (µW)", "#087e80"),
        (axes[1], motion, "Peak motion (mm)", "#3857a0"),
    ]:
        ax.plot(speeds, values, ".-", color=color, lw=2, ms=7)
        ax.fill_between(speeds, values, color=color, alpha=0.09)
        ax.set(xlim=(0.5, 5), ylim=(0, 1.18 * max(values)), ylabel=label)
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color="#dce4ed")
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=6, colors="#43556a")
        i = np.argmax(values)
        ax.annotate(f"{values[i]:.2f} at {speeds[i]:.1f} m/s", (speeds[i], values[i]),
                    xytext=(14, -4), textcoords="offset points", color=color, weight="bold")
    axes[1].set_xlabel("Wind speed (m/s)", labelpad=9)
    output = Path(__file__).parent / "docs" / "wind-response.png"
    output.parent.mkdir(exist_ok=True)
    fig.savefig(output, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
