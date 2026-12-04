# robust-stats-outliers

Robust statistics toolkit: median and MAD, modified z-scores, IQR fences, trimmed mean, Huber mean, and three outlier-flagging methods compared on contaminated data.

## Real output (python demo.py, 100 clean samples N(50,5) plus 3 planted outliers 200, 210, -80)

```
n=103, 3 planted outliers: 200, 210, -80
mean 52.14  median 50.47  std 25.48  MAD 3.64
trimmed mean (10%): 50.46   huber mean: 50.48
   z: flagged [200.0, 210.0, -80.0]
 mad: flagged [200.0, 210.0, -80.0]
 iqr: flagged [200.0, 210.0, -80.0]
IQR fences: [36.1, 64.6]
robust z of 200: 27.7   classic z of 200: 5.8
```

## What the output shows

- The plain mean moves from 50 to 52.14 under 3% contamination; trimmed and Huber means stay at 50.46/50.48, next to the true center.
- All three flagging methods find exactly the 3 planted outliers here, but the classic z-score is the fragile one: its own cut is 3, and the outliers inflate the std from 5 to 25.5, so a slightly closer outlier would have slipped under it (masking). The robust z of the same point is 27.7.

## Honest limits

- MAD methods fail when more than 50% of data is contaminated or the data is heavily skewed; these tools assume a roughly symmetric clean core.
- Constant data has MAD 0; robust_z returns zeros instead of dividing by zero.

## Run

```
pip install -r requirements.txt
python demo.py
python -m pytest -q   # 8 tests
```
