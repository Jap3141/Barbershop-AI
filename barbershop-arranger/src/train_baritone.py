import os
import sys
import subprocess

if __name__ == "__main__":
    print("Launching Model C (Baritone) Training...")
    # Assumes stitch.py provides lead + ground-truth bass + ground-truth tenor
    subprocess.run([sys.executable, "src/train.py", "--stage", "baritone", "--data_dir", "data/augmented"], check=True)