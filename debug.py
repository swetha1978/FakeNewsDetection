# Debug script to check basic functionality
import matplotlib.pyplot as plt
import seaborn as sns
import os

print("Testing plot creation...")

# Test 1: Simple plot
plt.figure(figsize=(8, 6))
plt.plot([1, 2, 3, 4], [1, 4, 2, 3])
plt.title("Test Plot")
plt.savefig('test_plot.png')
plt.close()  # Important: close the figure

print("✅ test_plot.png created")

# Test 2: Check if files are being saved
if os.path.exists('test_plot.png'):
    print("✅ File saving works correctly")
else:
    print("❌ File saving failed - check permissions")

print("Current directory:", os.getcwd())
print("Files in directory:", os.listdir('.'))