import numpy as np
from robust import flag_outliers, huber_mean, iqr_fences, mad, robust_z, trimmed_mean

rng = np.random.default_rng(0)
clean = rng.normal(50, 5, 100)
data = np.r_[clean, [200.0, 210.0, -80.0]]  # 3 planted outliers
print(f"n={len(data)}, 3 planted outliers: 200, 210, -80")
print(f"mean {data.mean():.2f}  median {np.median(data):.2f}  std {data.std():.2f}  MAD {mad(data):.2f}")
print(f"trimmed mean (10%): {trimmed_mean(data):.2f}   huber mean: {huber_mean(data):.2f}")
for meth in ("z", "mad", "iqr"):
    fl = flag_outliers(data, meth)
    print(f"{meth:>4}: flagged {data[fl].round(1).tolist()}")
lo, hi = iqr_fences(data)
print(f"IQR fences: [{lo:.1f}, {hi:.1f}]")
print(f"robust z of 200: {robust_z(data)[100]:.1f}   classic z of 200: {(200-data.mean())/data.std():.1f}")
