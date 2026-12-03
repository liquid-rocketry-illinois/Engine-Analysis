# Encore Engine Analysis Code

Authors: Jack Dean, Andrew Park, Zach Yashar, Alec Wojcik, Claude

## Running it

```
python main.py      # the full analysis: edit the INPUTS block at the top of main.py first
python run_box.py   # run box (tank pressure sweep) plots - uses the contour/channel csvs main.py wrote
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
| **Film cooling model** (change the model here) | `encore/film_model.py` |
| Film cooling plumbing (applies the model to the solvers) | `encore/film_cooling.py` |
| Film hole orifice sizing | `encore/film_holes.py` |
| Running the solvers, printing, case csvs | `encore/heat_transfer.py` |
| Wall stresses and yield margins | `encore/stress.py` |
| Every plot | `encore/plotting.py` |

`playground.py` is a scratch file for testing the stress functions. `archive/` holds old files that
nothing uses any more (they are not kept up to date with the package).
