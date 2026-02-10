from EnGen import EngineContour
#pip install ezdxf
import tkinter as tk
from tkinter import filedialog
import pandas as pd
import ezdxf
import matplotlib.pyplot as plt
import numpy as np
from rocketcea.cea_obj import add_new_fuel

# --------Functions -------------------- #
def save_csv(array, filename):
    """
    Save a NumPy array to CSV.
    Requires an explicit filename (no input prompts).
    """
    # Add extension if missing
    if not filename.lower().endswith(".csv"):
        filename += ".csv"

    df = pd.DataFrame(array)
    df.to_csv(filename, index=False)
    print(f"CSV saved to: {filename}")


def save_dxf(array, filename):
    """
    Save a NumPy array to DXF.
    Requires an explicit filename (no input prompts).
    """
    # Add extension if missing
    if not filename.lower().endswith(".dxf"):
        filename += ".dxf"

    doc = ezdxf.new("R2010")
    msp = doc.modelspace()

    msp.add_lwpolyline(array.tolist())
    doc.saveas(filename)

    print(f"DXF saved to: {filename}")


# ---------------------------- actual stuff / inputs------------------------#

input_names = [
            "Thrust N",
            "OF Ratio",
            "Chamber Pressure psi",
            "L Star m",
            "Exit Pressure bar",
            "Chamber Diameter in",
            "Contraction degrees",
            "Nozzle Percentage 0-1",
            "Rounding Digits",
            "Oxidizer",
            "Fuel"]

card = """
        fuel C3H8O-2propanol C 3 H 8 O 1    wt%=70.0
        h,cal=-65133.     t(k)=298.15   rho=0.786
        fuel water H 2.0 O 1.0  wt%=30.0
        h,cal=-68308.  t(k)=298.15 rho,g/cc = 0.9998
        """
add_new_fuel('IPA70', card)

engine = EngineContour(Thrust=4500, r_of=1.36, p_c=350, L=1.2, p_e=1,
                 chamberdia=6, Contraction_angle=np.deg2rad(35),
                 L_f=1, digits=10, oxidizerName="LOX", fuel_Name="IPA70")

engine.size_engine()

fig = engine.plot_contour()

plt.show()

array = engine.get_array()


#save_csv(array, 'contour.csv')

#save_dxf(array, 'contour.dxf')
