"""
encore - the library behind main.py. Each module does one job:

GEOMETRY
    contour_design.py     throat sizing, Rao bell + chamber contour, csv / dxf export
    contour_parser.py     reads the contour csv into per-station arrays (x, r, A, throat, ...)
    channel_geometry.py   regen channel dimension profiles (t_BW, fin, h_c, derived width a)

PROPERTIES
    combustion.py         CEA (LOX / IPA70) numbers and Cantera gas transport properties
    coolant_props.py      70 / 30 IPA / water (by volume) coolant: rho, cp, mu, k, T_sat, h_fg, vapor
    materials.py          Inconel 718: k, cp, density, yield, modulus, CTE, Poisson ratio

PHYSICS
    isentropic.py         Mach, static T and p along the contour
    correlations.py       Bartz, coolant Nusselt, friction factor, thermal resistances
    engine_setup.py       Engine (the inputs) and EngineSetup (per-station arrays, built once)
    thermal_network.py    one station's resistance network + the axially insulated steady solve
    axial_conduction.py   steady solve with axial conduction in the wall
    transient_solver.py   transient wall temperature solver
    film_model.py         THE film cooling model, NASA SP-8124 (edit this file to change the model)
    film_cooling.py       film rows from fuel %, core O/F, per-case film + solve, reports
    film_holes.py         orifice sizing of the film holes
    film_layout.py        film design (rows, positions, flows for a target SF) and row position optimizer

DRIVERS AND OUTPUT
    performance.py        thrust and Isp with the film coolant as a second stream
    heat_transfer.py      runs the solvers for the worst / nominal / best cases, prints, saves csvs
    stress.py             wall stresses and yield margins from the case csvs
    plotting.py           every figure, plus save_figure
    constants.py          unit conversions
"""
