"""
encore - the library behind main.py. Each module does one job:

GEOMETRY
    contour_design.py     throat sizing, Rao bell + chamber contour, csv / dxf export
    contour_parser.py     reads the contour csv into per-station arrays (x, r, A, throat, ...)
    channel_geometry.py   regen channel dimension profiles (t_BW, fin, h_c, derived width a)

PROPERTIES
    combustion.py         CEA (LOX / IPA70) numbers and Cantera gas transport properties
    coolant_props.py      70 % IPA / 30 % water coolant: rho, cp, mu, k, saturation temperature
    materials.py          Inconel 718: k, cp, density, yield, modulus, CTE, Poisson ratio

PHYSICS
    isentropic.py         Mach, static T and p along the contour
    correlations.py       Bartz, coolant Nusselt, friction factor, thermal resistances
    engine_setup.py       Engine (the inputs) and EngineSetup (per-station arrays, built once)
    thermal_network.py    one station's resistance network + the axially insulated steady solve
    axial_conduction.py   steady solve with axial conduction in the wall
    transient_solver.py   transient wall temperature solver
    film_model.py         THE film cooling model (edit this file to change the model)
    film_cooling.py       plumbing that applies the film model to the solvers
    film_holes.py         orifice sizing of the film holes

DRIVERS AND OUTPUT
    heat_transfer.py      runs the solvers for the worst / nominal / best cases, prints, saves csvs
    stress.py             wall stresses and yield margins from the case csvs
    plotting.py           every figure, plus save_figure
    constants.py          unit conversions
"""
