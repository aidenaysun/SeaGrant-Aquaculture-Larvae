import numpy as np

# Read the raw binary file as 32-bit floating point numbers (the PyTorch default)
weights = np.fromfile("weights/checkpoint_best_total/data/0", dtype=np.float32)

print(f"Total numbers in this file: {len(weights)}")
print("First 10 numbers:", weights[:10])