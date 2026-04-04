import sys
print("Starting imports...", flush=True)

try:
    import matplotlib
    print("matplotlib done", flush=True)
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    print("pyplot done", flush=True)
except Exception as e:
    print(f"Error in matplotlib: {e}")

try:
    import pandas as pd
    print("pandas done", flush=True)
except Exception as e:
    print(f"Error in pandas: {e}")

try:
    import numpy as np
    print("numpy done", flush=True)
except Exception as e:
    print(f"Error in numpy: {e}")

try:
    import joblib
    print("joblib done", flush=True)
except Exception as e:
    print(f"Error in joblib: {e}")

try:
    from sklearn.ensemble import RandomForestClassifier
    print("sklearn done", flush=True)
except Exception as e:
    print(f"Error in sklearn: {e}")

try:
    import seaborn as sns
    print("seaborn done", flush=True)
except Exception as e:
    print(f"Error in seaborn: {e}")

print("All done!", flush=True)
