"""
UAV Intrusion Detection - Data Preprocessing
Parses the heterogeneous CSV into four clean sub-datasets:
  - net_A : Network Schema A (IP/TCP/UDP features)  → benign / DoS attack / Replay
  - net_B : Network Schema B (WLAN/Radiotap features) → evil_twin / FDI
  - tel_T1: Telemetry Schema T1 (basic flight sensors) → benign / DoS attack / Replay
  - tel_T2: Telemetry Schema T2 (DJI Tello sensors)   → evil_twin
"""

import os
import warnings
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

warnings.filterwarnings("ignore")

DATA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Dataset.csv")
OUT_DIR   = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

# ---------------------------------------------------------------------------
# Column definitions per schema
# ---------------------------------------------------------------------------

NET_A_COLS = [
    "timestamp_c", "frame.number", "frame.len", "frame.protocols", "wlan.duration",
    "wlan.ra", "wlan.ta", "wlan.da", "wlan.sa", "wlan.bssid", "wlan.frag", "wlan.seq",
    "llc.type", "ip.hdr_len", "ip.len", "ip.id", "ip.flags", "ip.ttl", "ip.proto",
    "ip.src", "ip.dst", "tcp.srcport", "tcp.dstport", "tcp.seq_raw", "tcp.ack_raw",
    "tcp.hdr_len", "tcp.flags", "tcp.window_size", "tcp.options", "udp.srcport",
    "udp.dstport", "udp.length", "data.data", "data.len", "wlan.fc.type",
    "wlan.fc.subtype", "time_since_last_packet", "class",
]

NET_B_COLS = [
    "timestamp_c", "frame.number", "frame.len", "wlan.ta", "wlan.sa", "wlan.ra",
    "wlan.da", "wlan.bssid", "wlan.duration", "wlan.frag", "wlan.seq", "wlan.fc.type",
    "wlan.fc.subtype", "wlan.flags", "wlan.fcs", "wlan.fcs.status", "wlan.qos",
    "wlan.qos.priority", "wlan.qos.ack", "wlan.ccmp.extiv", "wlan.wep.key",
    "data.len", "radiotap.hdr_length", "radiotap.antenna_signal",
    "radiotap.signal_quality", "radiotap.channel.flags.ofdm",
    "radiotap.channel.flags.cck", "wlan_radio.datarate", "wlan_radio.channel",
    "wlan_radio.frequency", "wlan_radio.signal_strength",
    "wlan_radio.noise_level", "wlan_radio.snr", "wlan_radio.preamble", "class",
]

TEL_T1_COLS = [
    "timestamp_p", "height", "x_speed", "y_speed", "z_speed", "pitch", "roll", "yaw",
    "temperature", "distance", "barometer", "flight_time", "battery",
    "mp_distance_x", "mp_distance_y", "mp_distance_z", "class",
]

TEL_T2_COLS = [
    "timestamp_p", "mid", "x", "y", "z", "pitch", "roll", "yaw",
    "vgx", "vgy", "vgz", "templ", "temph", "tof", "h", "bat",
    "baro", "time", "agx", "agy", "agz", "class",
]

# Feature columns to keep after dropping timestamps and identifiers
NET_A_FEATURES = [
    "frame.len", "frame.protocols", "wlan.duration", "wlan.frag", "wlan.seq",
    "llc.type", "ip.hdr_len", "ip.len", "ip.id", "ip.flags", "ip.ttl", "ip.proto",
    "ip.src", "ip.dst", "tcp.srcport", "tcp.dstport", "tcp.seq_raw", "tcp.ack_raw",
    "tcp.hdr_len", "tcp.flags", "tcp.window_size", "tcp.options", "udp.srcport",
    "udp.dstport", "udp.length", "data.data", "data.len", "wlan.fc.type",
    "wlan.fc.subtype", "time_since_last_packet",
]

NET_B_FEATURES = [
    "frame.len", "wlan.duration", "wlan.frag", "wlan.seq", "wlan.fc.type",
    "wlan.fc.subtype", "wlan.flags", "wlan.fcs", "wlan.fcs.status", "wlan.qos",
    "wlan.qos.priority", "wlan.qos.ack", "wlan.ccmp.extiv", "wlan.wep.key",
    "data.len", "radiotap.hdr_length", "radiotap.antenna_signal",
    "radiotap.signal_quality", "radiotap.channel.flags.ofdm",
    "radiotap.channel.flags.cck", "wlan_radio.datarate", "wlan_radio.channel",
    "wlan_radio.frequency", "wlan_radio.signal_strength",
    "wlan_radio.noise_level", "wlan_radio.snr", "wlan_radio.preamble",
]

TEL_T1_FEATURES = [
    "height", "x_speed", "y_speed", "z_speed", "pitch", "roll", "yaw",
    "temperature", "distance", "barometer", "flight_time", "battery",
    "mp_distance_x", "mp_distance_y", "mp_distance_z",
]

TEL_T2_FEATURES = [
    "x", "y", "z", "pitch", "roll", "yaw",
    "vgx", "vgy", "vgz", "templ", "temph", "tof", "h", "bat",
    "baro", "agx", "agy", "agz",
]

# Shared feature space for merged T1+T2 telemetry
# T1 → canonical name ← T2
TEL_MERGE_MAP = {
    # T1 col      canonical      T2 col
    "height":    ("altitude",    "h"),
    "x_speed":   ("speed_x",     "vgx"),
    "y_speed":   ("speed_y",     "vgy"),
    "z_speed":   ("speed_z",     "vgz"),
    "pitch":     ("pitch",       "pitch"),
    "roll":      ("roll",        "roll"),
    "yaw":       ("yaw",         "yaw"),
    "temperature":("temperature","templ"),
    "barometer": ("barometer",   "baro"),
    "battery":   ("battery",     "bat"),
}
TEL_MERGED_FEATURES = [v[0] for v in TEL_MERGE_MAP.values()]

VALID_LABELS = {"benign", "DoS attack", "Replay", "evil_twin", "FDI", "DoS"}
LABEL_MAP    = {"DoS": "DoS attack"}


# ---------------------------------------------------------------------------
# Schema detection
# ---------------------------------------------------------------------------

def _detect_schema(row_values):
    s = ",".join(str(v) for v in row_values if pd.notna(v) and str(v) != "")
    if "timestamp_c" not in s:
        if "timestamp_p" not in s:
            return None
        return ("tel", "T2") if "agx" in s else ("tel", "T1")
    return ("net", "B") if "radiotap" in s else ("net", "A")


# ---------------------------------------------------------------------------
# Loader: returns four lists of DataFrames, one per schema
# ---------------------------------------------------------------------------

def load_and_split(path=DATA_PATH):
    schema_cols = {
        ("net", "A"): NET_A_COLS,
        ("net", "B"): NET_B_COLS,
        ("tel", "T1"): TEL_T1_COLS,
        ("tel", "T2"): TEL_T2_COLS,
    }
    buckets = {k: [] for k in schema_cols}

    raw = pd.read_csv(path, header=None, dtype=str, low_memory=False)

    current_key  = None
    current_ncol = None
    buffer       = []

    def _flush():
        if buffer and current_key is not None:
            cols = schema_cols[current_key]
            df   = pd.DataFrame(buffer, columns=cols[:len(buffer[0])])
            buckets[current_key].append(df)

    for _, row in raw.iterrows():
        values   = row.tolist()
        detected = _detect_schema(values)
        if detected is not None:
            _flush()
            buffer       = []
            current_key  = detected
            current_ncol = len(schema_cols[detected])
        else:
            if current_key is not None:
                buffer.append(values[:current_ncol])

    _flush()

    segments = {k: pd.concat(v, ignore_index=True) if v else pd.DataFrame()
                for k, v in buckets.items()}
    return segments


# ---------------------------------------------------------------------------
# Cleaning
# ---------------------------------------------------------------------------

def clean(df, feature_cols, label_col="class"):
    df = df.copy()
    # Keep only recognised labels
    df = df[df[label_col].isin(VALID_LABELS)].copy()
    df[label_col] = df[label_col].replace(LABEL_MAP)
    # Numeric conversion
    df[feature_cols] = df[feature_cols].apply(pd.to_numeric, errors="coerce")
    df.dropna(subset=feature_cols, inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df


# ---------------------------------------------------------------------------
# Encode, scale, SMOTE, split
# ---------------------------------------------------------------------------

def drop_zero_variance(df, feature_cols):
    """Remove constant features (zero variance) — they carry no information."""
    cols_to_keep = [c for c in feature_cols if df[c].std() > 0]
    dropped = set(feature_cols) - set(cols_to_keep)
    if dropped:
        print(f"    Dropping {len(dropped)} zero-variance feature(s): {sorted(dropped)}")
    return cols_to_keep


def encode_and_scale(df, feature_cols, label_col="class"):
    feature_cols = drop_zero_variance(df, feature_cols)
    le  = LabelEncoder()
    y   = le.fit_transform(df[label_col])
    X   = df[feature_cols].values.astype(np.float32)
    scaler = StandardScaler()
    X      = scaler.fit_transform(X)
    return X, y, scaler, le, feature_cols


def apply_smote(X, y, random_state=42):
    unique, counts = np.unique(y, return_counts=True)
    min_count = counts.min()
    k = min(5, min_count - 1)
    if k < 1:
        print(f"    Skipping SMOTE — min class size={min_count}")
        return X, y
    smote = SMOTE(random_state=random_state, k_neighbors=k)
    return smote.fit_resample(X, y)


def split_data(X, y, test_size=0.2, val_size=0.1, random_state=42):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
    val_ratio = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=val_ratio, stratify=y_train, random_state=random_state
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


# ---------------------------------------------------------------------------
# Save helpers
# ---------------------------------------------------------------------------

def save_split(prefix, X_train, X_val, X_test, y_train, y_val, y_test,
               feature_names, label_names, out_dir=OUT_DIR):
    os.makedirs(out_dir, exist_ok=True)
    for tag, arr in [("X_train", X_train), ("X_val", X_val), ("X_test", X_test),
                     ("y_train", y_train), ("y_val", y_val), ("y_test", y_test)]:
        np.save(f"{out_dir}/{prefix}_{tag}.npy", arr)
    pd.DataFrame({"feature": feature_names}).to_csv(
        f"{out_dir}/{prefix}_features.csv", index=False)
    pd.DataFrame({"label": label_names}).to_csv(
        f"{out_dir}/{prefix}_classes.csv", index=False)


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def process_one(name, df, feature_cols, use_smote=True):
    print(f"\n--- {name} ---")
    print(f"  Raw rows: {len(df)}")
    print(f"  Class distribution:\n{df['class'].value_counts().to_string()}")
    X, y, scaler, le, feature_cols = encode_and_scale(df, feature_cols)
    if use_smote:
        X, y = apply_smote(X, y)
        unique, counts = np.unique(y, return_counts=True)
        print(f"  After SMOTE: {len(y)} samples | " +
              " | ".join(f"{le.classes_[c]}:{n}" for c, n in zip(unique, counts)))
    return split_data(X, y), le.classes_.tolist(), feature_cols


def run():
    print("Loading dataset ...")
    segs = load_and_split()

    # --- Network A ---
    net_a = clean(segs[("net", "A")], NET_A_FEATURES)
    (Xtr, Xv, Xte, ytr, yv, yte), labels, feats = process_one(
        "Network-A (IP/TCP/UDP)", net_a, NET_A_FEATURES)
    save_split("net_A", Xtr, Xv, Xte, ytr, yv, yte, feats, labels)
    na_tr, na_v, na_te = len(ytr), len(yv), len(yte)

    # --- Network B ---
    net_b = clean(segs[("net", "B")], NET_B_FEATURES)
    (Xtr, Xv, Xte, ytr, yv, yte), labels, feats = process_one(
        "Network-B (WLAN/Radiotap)", net_b, NET_B_FEATURES)
    save_split("net_B", Xtr, Xv, Xte, ytr, yv, yte, feats, labels)
    nb_tr, nb_v, nb_te = len(ytr), len(yv), len(yte)

    # --- Telemetry T1 ---
    tel_t1 = clean(segs[("tel", "T1")], TEL_T1_FEATURES)
    (Xtr, Xv, Xte, ytr, yv, yte), labels, feats = process_one(
        "Telemetry-T1 (basic sensors)", tel_t1, TEL_T1_FEATURES)
    save_split("tel_T1", Xtr, Xv, Xte, ytr, yv, yte, feats, labels)
    t1_tr, t1_v, t1_te = len(ytr), len(yv), len(yte)

    # --- Telemetry merged (T1 + T2 aligned to common feature space) ---
    tel_t1_raw = clean(segs[("tel", "T1")], list(TEL_MERGE_MAP.keys()))
    tel_t2_raw = clean(segs[("tel", "T2")],
                       [v[1] for v in TEL_MERGE_MAP.values()])

    # Rename T1 columns to canonical names
    t1_rename = {k: v[0] for k, v in TEL_MERGE_MAP.items()}
    t1_merged  = tel_t1_raw.rename(columns=t1_rename)[TEL_MERGED_FEATURES + ["class"]]

    # Rename T2 columns to canonical names
    t2_rename = {v[1]: v[0] for v in TEL_MERGE_MAP.values()}
    t2_merged  = tel_t2_raw.rename(columns=t2_rename)[TEL_MERGED_FEATURES + ["class"]]

    tel_merged = pd.concat([t1_merged, t2_merged], ignore_index=True)

    (Xtr, Xv, Xte, ytr, yv, yte), labels, feats = process_one(
        "Telemetry-Merged (T1+T2)", tel_merged, TEL_MERGED_FEATURES)
    save_split("tel_merged", Xtr, Xv, Xte, ytr, yv, yte, feats, labels)
    tm_tr, tm_v, tm_te = len(ytr), len(yv), len(yte)

    print("\n========== Summary ==========")
    print(f"  net_A      — train:{na_tr:>6}  val:{na_v:>5}  test:{na_te:>5}")
    print(f"  net_B      — train:{nb_tr:>6}  val:{nb_v:>5}  test:{nb_te:>5}")
    print(f"  tel_T1     — train:{t1_tr:>6}  val:{t1_v:>5}  test:{t1_te:>5}")
    print(f"  tel_merged — train:{tm_tr:>6}  val:{tm_v:>5}  test:{tm_te:>5}")
    print(f"\nAll files saved to {OUT_DIR}/")


if __name__ == "__main__":
    run()
