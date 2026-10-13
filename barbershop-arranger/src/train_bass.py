import os
import sys
import subprocess

# Simple wrapper to satisfy the spec requirement for train_bass.py
if __name__ == "__main__":
    print("Launching Model A (Bass) Training...")
    # Uses subprocess to safely handle file paths with spaces
    subprocess.run([sys.executable, "src/train.py", "--stage", "bass", "--data_dir", "data/augmented"], check=True)