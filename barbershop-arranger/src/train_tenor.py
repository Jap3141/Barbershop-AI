import os
import sys
import subprocess

if __name__ == "__main__":
    print("Launching Model B (Tenor) Training...")
    # Assumes stitch.py will automatically provide lead + ground-truth bass
    subprocess.run([sys.executable, "src/train.py", "--stage", "tenor", "--data_dir", "data/augmented"], check=True)