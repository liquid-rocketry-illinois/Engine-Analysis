# Encore Engine Analysis Code

Authors: Jack Dean, Andrew Park, Zach Yashar, Alec Wojcik, Claude

## Running it

```
python main.py      # the full analysis: edit the INPUTS block at the top of main.py first
python run_box/run_box.py   # run box (tank pressure sweep) - uses the contour/channel csvs main.py wrote
```

Set `SHOW_PLOTS = False` in `main.py` to only save the figures without opening windows.

## What it writes

| Output | What |
|---|---|
| `plots/*.png` | every figure, numbered in pipeline order (01 contour ... 09 stress) |
| `engine_contour.csv / .dxf / .png` | the engine contour |
| `channel_csvs/` | t_BW, fin width, channel height and width along x, plus `channel_dimensions.png` |
| `case_csvs/results_{worst,nominal,best}.csv` | steady heat transfer, one row per station (read by the stress step) |
| `transient_full_history.csv`, `engine_transient_temperature.gif` | only when `transient = True` |
| `film_design.json` | the film design every run uses (written by `DESIGN_FILM`) |
| `film_hole_layout.csv` | per row of film holes: x, count, diameter, angle, pressures, channel numbers |
| `film_holes_cad.csv` | every film hole: entry / exit points, axis and diameter in engine coordinates, for CAD |
| `run_box/plots/run_box_performance.png` | run box: chamber pressure, total flow, sea-level thrust, overall and core O/F |
| `run_box/plots/run_box_safety_factor.png` | run box: minimum safety factor, worst / nominal / best case |

## Film cooling

Inputs are in the film cooling block of `main.py`:

- `film_pct_injector`: % of the fuel sprayed onto the wall at the injector face. It is fed after the
  regen, so the channels keep it.
- `film_hole_rows`: one `(x [m], % of fuel)` entry per row of holes in the hot wall. Any number of rows.
  The holes are bled out of the regen channels; `film_holes_per_row` holes per row, staggered round the
  150 channels.
- `ofratio_is_core`: `True` keeps the core at O/F = `ofratio` and adds the film fuel on top. `False`
  takes the film fuel out of the core, which runs oxidizer-richer and hotter.

The model is NASA SP-8124 (1977), Appendices A and B (`encore/film_model.py`):

- A liquid film that boils off and is stripped away.
- A gas film downstream of it, entrained into the core by mixing.
- The two combined into a film-cooled adiabatic wall temperature.

Each case (worst / nominal / best) gets its own film, because how fast the film boils off depends on
that case's hot-gas heat transfer coefficient.

The film design a run uses is read from `film_design.json` (`USE_SAVED_FILM_DESIGN = True`), so no
search runs by default. Two search modes (`encore/film_layout.py`) write a new `film_design.json`:

- `DESIGN_FILM = True`: searches the row positions and flows, and the injector film, for a worst-case
  safety factor of at least `SF_TARGET` everywhere (`SF_FALLBACK` if that cannot be reached), with as
  little fuel as it finds. It uses differential evolution on all cores and takes tens of minutes.
- `OPTIMIZE_FILM_ROWS = True`: keeps the flows and moves the rows to raise the worst-case minimum SF.

The run prints:

- Each row's hole diameter, angle, length through the wall and the pressure across it. The same
  table, with the channel numbers each row's holes go in, is saved to `film_hole_layout.csv`.
- The channel pressure for one channel of each kind: inlet pressure, the injector-end pressure
  (chamber + injector stiffness), and the flow, velocity, regain and pressure difference at its hole.
- The thrust and Isp with the film included as a separate, unburned stream (`encore/performance.py`).

## Modelling the film holes in CAD

`main.py` writes `film_holes_cad.csv`, one line per hole, in engine coordinates (mm):

- **Axes:** X runs along the engine axis (contour x, throat at X = 0, positive toward the nozzle exit).
  Y and Z run across it.
- **Channel numbering:** channel 1 is centred on +Y (theta = 0). Channels count counter-clockwise
  looking from the nozzle exit toward the injector. Channel c is centred at
  theta = (c - 1) x 360 / 150 deg (2.4 deg apart).
- **Columns:** `exit_*` is where the hole meets the hot-gas surface; `entry_*` is where it starts on
  the channel floor; `(ax, ay, az)` is the unit axis from entry to exit; `D_mm` is the diameter.

To model a hole:

1. Draw a cylinder of diameter `D_mm` along the axis through the entry and exit points.
2. Run it about 0.2 mm past both points so it cuts cleanly through the wall.
3. Cut it from the hot wall (the channel floor).

Each row is one hole repeated round the engine. Model it once in its channel and pattern it
circularly every 360 x k / 150 deg, where k = 150 / holes per row (every 5th channel for 30 holes).
Start the pattern at the first channel listed for that row in `film_hole_layout.csv`.

Geometry rules the numbers already follow:

- The hole sits on the channel's centre plane, centred in the channel width.
- It points downstream at `hole_angle_deg` (30 deg) to the local hot-gas wall, not to the engine
  axis. In the convergent section the wall slopes at up to about 32 deg, so there the hole is
  about 62 deg to the engine axis.
- Its length through the wall is t_BW / sin(30 deg), 0.8 mm for a 0.4 mm wall. The run prints the
  entry and exit positions per row, and checks that the hole is narrower than the channel.

## Where things live

`main.py` holds the inputs and runs the pipeline top to bottom. Everything else is in `encore/`:

| Step | File |
|---|---|
| CEA numbers, gas transport properties | `encore/combustion.py` |
| Contour design and export | `encore/contour_design.py` |
| Reading the contour csv | `encore/contour_parser.py` |
| Channel dimension profiles, channel width | `encore/channel_geometry.py` |
| Isentropic flow along the contour | `encore/isentropic.py` |
| Bartz, coolant Nusselt, friction, thermal resistances | `encore/correlations.py` |
| Coolant (70 % IPA) properties | `encore/coolant_props.py` |
| Inconel 718 properties | `encore/materials.py` |
| Engine inputs and per-station setup | `encore/engine_setup.py` |
| Station resistance network, axially insulated solve | `encore/thermal_network.py` |
| Axial conduction solve | `encore/axial_conduction.py` |
| Transient solver | `encore/transient_solver.py` |
| **Film cooling model**, NASA SP-8124 (change the model here) | `encore/film_model.py` |
| Film rows from fuel %, core O/F, film applied per case | `encore/film_cooling.py` |
| Film hole orifice sizing | `encore/film_holes.py` |
| Film design and row position optimizer | `encore/film_layout.py` |
| Thrust and Isp (core + film streams) | `encore/performance.py` |
| Running the solvers, printing, case csvs | `encore/heat_transfer.py` |
| Wall stresses and yield margins | `encore/stress.py` |
| Every plot | `encore/plotting.py` |

`playground.py` is a scratch file for testing the stress functions. `archive/` holds old files that
nothing uses any more (they are not kept up to date with the package).
