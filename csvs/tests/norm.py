import numpy as np
import pandas as pd

LEFT_SHOULDER, RIGHT_SHOULDER = 11, 12
LEFT_HIP, RIGHT_HIP = 23, 24
LEFT_WRIST, RIGHT_WRIST = 15, 16

def _col(prefix, i): return f"{prefix}_{i}"

def normalize_row(row):
    # 1) collect landmarks into arrays
    X = np.array([row[_col("x", i)] for i in range(33)], dtype=float)
    Y = np.array([row[_col("y", i)] for i in range(33)], dtype=float)
    Z = np.array([row[_col("z", i)] for i in range(33)], dtype=float)

    # guard against NaNs
    if np.isnan(X[[LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_HIP, RIGHT_HIP]]).any():
        return None

    # 2) translate to mid-hip
    hip_mid = np.array([(X[LEFT_HIP] + X[RIGHT_HIP]) / 2.0,
                        (Y[LEFT_HIP] + Y[RIGHT_HIP]) / 2.0])
    X -= hip_mid[0]; Y -= hip_mid[1]

    # 3) scale by shoulder width
    shoulder_vec = np.array([X[RIGHT_SHOULDER] - X[LEFT_SHOULDER],
                             Y[RIGHT_SHOULDER] - Y[LEFT_SHOULDER]])
    shoulder_dist = np.linalg.norm(shoulder_vec) + 1e-8
    X /= shoulder_dist; Y /= shoulder_dist; Z /= shoulder_dist

    # 4) rotate so shoulders are horizontal
    angle = np.arctan2(shoulder_vec[1], shoulder_vec[0])  # radians
    ca, sa = np.cos(-angle), np.sin(-angle)               # rotate by -angle
    X_rot = ca * X - sa * Y
    Y_rot = sa * X + ca * Y
    X, Y = X_rot, Y_rot

    # 5) mirror to canonical stance:
    # make sure "right shoulder" is to the right of "left shoulder" in the normalized frame
    if X[RIGHT_SHOULDER] < X[LEFT_SHOULDER]:
        X = -X  # horizontal flip
        # also swap left/right indices to keep semantic names aligned
        swap_pairs = [(11,12),(13,14),(15,16),(17,18),(19,20),(21,22),(23,24),
                      (25,26),(27,28),(29,30),(31,32)]
        for a,b in swap_pairs:
            X[a], X[b] = X[b], X[a]
            Y[a], Y[b] = Y[b], Y[a]
            Z[a], Z[b] = Z[b], Z[a]

    # rebuild a dict of normalized features with prefix n_
    out = {}
    for i in range(33):
        out[f"nx_{i}"] = X[i]
        out[f"ny_{i}"] = Y[i]
        out[f"nz_{i}"] = Z[i]
    # derived feature AFTER normalization (example)
    out["n_reach"] = out["nz_15"] - out["nz_11"]
    return out

def normalize_dataframe(df):
    rows = []
    keep = df.reset_index(drop=True)
    for idx, row in keep.iterrows():
        nor = normalize_row(row)
        if nor is None:
            continue
        rows.append({**row.to_dict(), **nor})
    return pd.DataFrame(rows)


