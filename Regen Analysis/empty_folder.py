import os
import glob

folders = ['Tc', 'Tw', 'Twc', 'Twh']

for folder in folders:
    if not os.path.exists(folder):
        continue

    files = glob.glob(os.path.join(folder, "*.png"))

    for file in files:
        try:
            os.remove(file)
        except Exception as e:
            print(f"Error deleting {file}: {e}")

print("\nDone.")