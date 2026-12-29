# Vortex-induced vibration energy harvester

A wind harvester can produce its highest power at a speed it rarely encounters. This study explores how cylinder diameter, beam length, and electrical load affect the power a piezoelectric harvester delivers across a range of wind speeds.

## A narrow operating range

With a 30 mm cylinder, a 267 mm aluminum beam, and a 2.46 MΩ load, simulated mean power peaks at **40.53 µW at 1.3 m/s**. At 1.5 m/s it falls to **0.10 µW**. The beam moves most at the same speed that produces the most power, reaching **8.84 mm** of tip displacement.

![Simulated power and beam motion rise sharply between 0.9 and 1.3 m/s and fall almost to zero at 1.4 m/s.](docs/wind-response.png)

Across the 46 wind speeds in the model, this design delivers **3.93 µW of wind-weighted mean power**. The gap between peak and average output motivates the design question. Which combination of geometry and electrical load delivers the most power under typical winds while keeping tip motion within 22.5 mm?

## From airflow to electrical power

Vortices shed behind the cylinder drive a cantilever beam back and forth. A piezoelectric patch on the bending beam generates a voltage across a resistor. Changing the cylinder diameter affects both the wake and the mass at the tip of the beam. The [beam model](beam_properties.py) uses a linear fit to [six diameter and mass measurements](cylinder_data.py) to capture how that added mass shifts the natural frequency.

The [coupled equations](harvester_rhs.py) describe beam motion, voltage, and the wake. A [fourth-order Runge–Kutta solver](rk4_method.py) follows their evolution over 60 seconds in 30,000 steps. The final 20 seconds provide both the mean electrical power, calculated as the average of V²/R, and the largest absolute tip displacement.

## Design tradeoffs

Each candidate faces the same wind speeds, from 0.5 to 5.0 m/s in 0.1 m/s increments. The [power estimate](evaluate_design.py) gives more weight to speeds that occur more often under a [Weibull distribution](wind_weights.py) with shape 2 and scale 2.5 m/s. The weights sum to one over the sampled range. Even a low-probability speed can disqualify a design if it pushes the beam past the motion limit.

A grid of 27 designs spans cylinder diameters of 30–50 mm, beam lengths of 220–267 mm, and loads of 1–5 MΩ. The [coordinate search](coordinate_search.py) starts from the highest and lowest scoring feasible grid points when both are available. Comparing the two results shows how much the starting geometry and load influence the outcome. The search cannot guarantee a global optimum.

The [full study](final_project_main.py) checks the selected design with half the integration time step. It also compares the 40–60 s and 100–120 s windows at the wind speed contributing most to weighted power. These checks address numerical sensitivity. Physical performance, gust response, fatigue, and attachment strength remain unverified.

## Reproduce the chart

From the repository root, create a virtual environment with Python 3.11 or newer. On Windows, use the following PowerShell commands.

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe demo.py
```

On macOS or Linux, use the following commands.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python demo.py
```

The demo prints the peak and weighted results and regenerates [the chart](docs/wind-response.png). All input data is included.

| Entry point | Output |
| --- | --- |
| `demo.py` | Baseline chart and summary statistics |
| `final_project_main.py` | Design comparisons, optimization history, and numerical checks |
| `-m unittest -v` | Model and solver tests |

Each entry runs with the virtual environment's Python interpreter. The full study can take hours and pauses while plot windows are open.

## License

[GNU General Public License v3.0](LICENSE)
