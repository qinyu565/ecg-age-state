"""ECG waveform I/O, bandpass filtering, R-peak alignment, 250 Hz median beat extraction,
RR-based beat isolation, and 400 Hz padded preprocessing for the public 12-lead Lima model.
"""

from __future__ import annotations

import re
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.signal import butter, find_peaks, resample_poly, sosfiltfilt

LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
FS_RAW = 500
FS_BEAT = 250
PRE_MS = 400
POST_MS = 600
T_MS = np.arange(-PRE_MS, POST_MS, 1000.0 / FS_BEAT, dtype=np.float64)  # 250 samples; R peak at index 100
LIMA_PAD_EACH_SIDE = 48
LIMA_SIGNAL_LEN = 4000
LIMA_PADDED_LEN = LIMA_SIGNAL_LEN + 2 * LIMA_PAD_EACH_SIDE  # 4096


def beat_limits(rr_ms: float) -> tuple[float, float]:
    """Return active single-beat window [lo, hi] in ms relative to R peak: [-0.45*RR, +0.60*RR]."""
    return max(-float(PRE_MS), -0.45 * float(rr_ms)), min(float(POST_MS) - 1000.0 / FS_BEAT, 0.60 * float(rr_ms))


def isolate_beat(med_beat: np.ndarray, rr_ms: float) -> np.ndarray:
    """Clamp voltages outside [-0.45*RR, +0.60*RR] to boundary values to exclude adjacent beats.

    Supports both 2D arrays `(n_leads, 250)` and 1D arrays `(250,)`.
    """
    lo, hi = beat_limits(rr_ms)
    ia = int(np.searchsorted(T_MS, lo))
    ie = int(np.searchsorted(T_MS, hi, side="right") - 1)
    out = np.asarray(med_beat).copy()
    if out.ndim == 1:
        out[:ia] = out[ia]
        out[ie + 1 :] = out[ie]
    elif out.ndim == 2:
        out[:, :ia] = out[:, ia : ia + 1]
        out[:, ie + 1 :] = out[:, ie : ie + 1]
    else:
        raise ValueError(f"Expected 1D or 2D median beat, got shape {out.shape}")
    return out


def clamp_beat_fixed_window(beat_1d: np.ndarray, lo_ms: float, hi_ms: float) -> np.ndarray:
    """Clamp a 1D 250-sample beat outside [lo_ms, hi_ms] to boundary values (fixed-window sensitivity)."""
    ia = int(np.searchsorted(T_MS, lo_ms))
    ie = int(np.searchsorted(T_MS, hi_ms, side="right") - 1)
    out = np.asarray(beat_1d).copy()
    out[:ia] = out[ia]
    out[ie + 1 :] = out[ie]
    return out


def detect_r_anchors_500hz(sig_500: np.ndarray) -> tuple[np.ndarray, list[int]]:
    """Bandpass filter 12-lead 500 Hz ECG (0.5-40 Hz, clipped +/-8 mV) and detect lead II R-peak indices."""
    x = sosfiltfilt(
        butter(2, [0.5, 40.0], btype="band", fs=FS_RAW, output="sos"),
        np.nan_to_num(sig_500),
        axis=1,
    ).clip(-8.0, 8.0)
    band = sosfiltfilt(butter(2, [5.0, 15.0], btype="band", fs=FS_RAW, output="sos"), x, axis=1)
    energy = np.abs(np.diff(band, axis=1, prepend=band[:, :1])).sum(axis=0)
    energy = np.convolve(energy, np.ones(30) / 30.0, mode="same")
    peaks, _ = find_peaks(energy, distance=int(0.3 * FS_RAW), height=0.3 * np.percentile(energy, 99))
    half_win = int(0.06 * FS_RAW)
    anchors = [max(0, p - half_win) + int(np.argmax(x[1, max(0, p - half_win) : p + half_win])) for p in peaks]
    return x, anchors


def extract_median_beat_250(
    sig_raw: np.ndarray, fs: float, return_raw_median: bool = False
) -> tuple[np.ndarray | None, int, float, float] | tuple[np.ndarray | None, np.ndarray | None, int, float, float]:
    """Extract RR-isolated 12-lead 250 Hz median beat from 500 Hz or 1000 Hz raw 12-lead ECG (mV).

    Parameters
    ----------
    sig_raw : ndarray of shape (12, N)
        12-lead ECG in mV ordered as `LEADS`.
    fs : float
        Sampling rate in Hz (500 or 1000).
    return_raw_median : bool
        If True, also return the unisolated 250 Hz median beat before RR clamping.
    """
    if abs(fs - 1000.0) < 1e-6:
        sig_500 = resample_poly(sig_raw, 1, 2, axis=1)
    elif abs(fs - 500.0) < 1e-6:
        sig_500 = np.asarray(sig_raw, dtype=np.float64)
    else:
        raise ValueError(f"Unsupported sampling rate {fs} Hz; expected 500 or 1000 Hz.")

    x, anchors = detect_r_anchors_500hz(sig_500)
    pre = PRE_MS * FS_RAW // 1000
    post = POST_MS * FS_RAW // 1000
    beats = [x[:, a - pre : a + post] for a in anchors if a - pre >= 0 and a + post <= x.shape[1]]
    if len(beats) < 3:
        if return_raw_median:
            return None, None, len(beats), float("nan"), float("nan")
        return None, len(beats), float("nan"), float("nan")

    beats_arr = np.stack(beats, axis=0)
    med_500 = np.median(beats_arr, axis=0)
    qual = float(np.median([np.corrcoef(b[1], med_500[1])[0, 1] for b in beats_arr]))
    rr_ms = float(np.median(np.diff(anchors)) * 1000.0 / FS_RAW)
    med_250 = resample_poly(med_500, 1, 2, axis=1)
    iso = isolate_beat(med_250, rr_ms).astype(np.float32)
    if return_raw_median:
        return iso, med_250.astype(np.float32), len(beats), rr_ms, qual
    return iso, len(beats), rr_ms, qual


def read_wfdb_12lead_mv(record_path: str | Path) -> tuple[np.ndarray, float, list[str]]:
    """Read a WFDB 12-lead record in standard lead order `(12, N)` in mV."""
    import wfdb

    sig, fields = wfdb.rdsamp(str(record_path))
    fs = float(fields["fs"])
    names = [s.strip() for s in fields["sig_name"]]
    upper_map = {n.upper(): idx for idx, n in enumerate(names)}
    order = [upper_map[lead.upper()] for lead in LEADS]
    sig = np.nan_to_num(sig[:, order]).T.astype(np.float64)
    units = [u.lower() for u in fields["units"]]
    for i, idx in enumerate(order):
        if units[idx] in ("uv", "μv"):
            sig[i] /= 1000.0
        elif units[idx] != "mv":
            raise ValueError(f"Unsupported WFDB unit '{units[idx]}' in {record_path}")
    return sig, fs, LEADS


def to_lima_input(sig_raw: np.ndarray, fs: float) -> np.ndarray:
    """Resample 12-lead ECG (mV) to 400 Hz (4,000 samples) and symmetrically zero-pad by 48 to 4,096.

    Note: The official ×2 voltage scale factor is applied at model inference (`scale=2.0`).
    """
    if abs(fs - 1000.0) < 1e-6:
        x400 = resample_poly(sig_raw, 2, 5, axis=1)
    elif abs(fs - 500.0) < 1e-6:
        x400 = resample_poly(sig_raw, 4, 5, axis=1)
    elif abs(fs - 400.0) < 1e-6:
        x400 = np.asarray(sig_raw, dtype=np.float64)
    else:
        raise ValueError(f"Unsupported sampling rate {fs} Hz for Lima preprocessing.")

    n_got = x400.shape[1]
    if n_got > LIMA_SIGNAL_LEN:
        start = (n_got - LIMA_SIGNAL_LEN) // 2
        x400 = x400[:, start : start + LIMA_SIGNAL_LEN]
    elif n_got < LIMA_SIGNAL_LEN:
        p0 = (LIMA_SIGNAL_LEN - n_got) // 2
        x400 = np.pad(x400, [(0, 0), (p0, LIMA_SIGNAL_LEN - n_got - p0)])
    return np.pad(x400, ((0, 0), (LIMA_PAD_EACH_SIDE, LIMA_PAD_EACH_SIDE))).astype(np.float32)


def read_usstdb_w_file(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Decode a 500 Hz binary `.W` recording from USSTDB into limb leads II and III (mV)."""
    raw = Path(path).read_bytes()
    b = np.frombuffer(raw[4096:], dtype=np.uint8)
    nums = (b[1::2].astype(np.int32) % 16) * 256 + b[0::2].astype(np.int32)
    ecg = ((nums - 2048.0) / 241.0).reshape(-1, 8)
    return ecg[:, 0].astype(np.float64), ecg[:, 1].astype(np.float64)


def parse_usstdb_sections(sec_str: str) -> list[tuple[int, int]]:
    """Parse `[start, end]` clean interval strings from the USSTDB registry spreadsheet."""
    s = str(sec_str).strip()
    if not s or s.upper() == "NULL":
        return []
    return [(int(a), int(b)) for a, b in re.findall(r"\[\s*(\d+)\s*,\s*(\d+)\s*\]", s)]


def read_xlsx_sheet1_rows(path: str | Path) -> list[list[str]]:
    """Lightweight dependency-free reader for the first worksheet of an `.xlsx` registry file."""
    with zipfile.ZipFile(path) as zf:
        ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
        sst = []
        if "xl/sharedStrings.xml" in zf.namelist():
            tree = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in tree.findall("m:si", ns):
                sst.append("".join(t.text or "" for t in si.findall(".//m:t", ns)))
        sheet = ET.fromstring(zf.read("xl/worksheets/sheet1.xml"))
        rows = []
        for r in sheet.findall(".//m:sheetData/m:row", ns):
            vals = []
            for c in r.findall("m:c", ns):
                t = c.attrib.get("t")
                v = c.find("m:v", ns)
                if v is None:
                    is_el = c.find("m:is", ns)
                    val = "".join(x.text or "" for x in is_el.findall(".//m:t", ns)) if is_el is not None else ""
                elif t == "s":
                    val = sst[int(v.text)]
                else:
                    val = v.text
                vals.append(val)
            rows.append(vals)
    return rows


def extract_usstdb_lead2_median(
    ii_500: np.ndarray,
    sections: list[tuple[int, int]],
    rpeaks_by_seg: dict[int, list[int]] | list[list[int]] | None = None,
    rpeaks_are_local: bool = True,
) -> tuple[np.ndarray | None, np.ndarray | None, int, float, float]:
    """Extract 250 Hz Lead II RR-isolated and raw median beats from USSTDB 500 Hz recordings.

    Within each artifact-free section `[s0, s1]`:
      - Annotated R peaks are enforced to be strictly increasing (> 250 ms spacing) and
        refined to the local Lead II maximum within +/-30 ms strictly inside `[s0, s1]`.
      - Only physiological RR intervals in `[300, 1600]` ms (`[150, 800]` samples at 500 Hz)
        are retained.
      - Complete beats over `[-400, +600]` ms must lie strictly inside `[s0, s1]`.
      - At least 3 complete beats and at least 2 valid RR intervals are required.
    """
    x = sosfiltfilt(
        butter(2, [0.5, 40.0], btype="band", fs=FS_RAW, output="sos"),
        np.nan_to_num(ii_500),
    ).clip(-8.0, 8.0)
    pre = PRE_MS * FS_RAW // 1000
    post = POST_MS * FS_RAW // 1000
    win = int(0.03 * FS_RAW)
    min_rr_samp = int(0.30 * FS_RAW)   # 300 ms
    max_rr_samp = int(1.60 * FS_RAW)   # 1,600 ms
    min_mono_samp = int(0.25 * FS_RAW)  # 250 ms typo-guard spacing

    beats = []
    rr_samples: list[int] = []
    for seg_idx, (s0, s1) in enumerate(sections):
        s0_i = max(0, int(s0))
        s1_i = min(len(x), int(s1))
        if s1_i <= s0_i:
            continue

        seg_peaks: list[int] = []
        if isinstance(rpeaks_by_seg, dict):
            seg_peaks = [int(r) for r in rpeaks_by_seg.get(seg_idx, [])]
        elif isinstance(rpeaks_by_seg, list) and seg_idx < len(rpeaks_by_seg):
            seg_peaks = [int(r) for r in rpeaks_by_seg[seg_idx]]

        if len(seg_peaks) >= 2:
            clean_p: list[int] = []
            for p in seg_peaks:
                if not clean_p or p > clean_p[-1] + min_mono_samp:
                    clean_p.append(p)
            anchors = []
            for p in clean_p:
                gp = (s0_i + p) if rpeaks_are_local else p
                lo, hi = max(s0_i, gp - win), min(s1_i, gp + win + 1)
                if hi <= lo:
                    continue
                anchors.append(lo + int(np.argmax(x[lo:hi])))
        elif rpeaks_by_seg is None:
            seg = x[s0_i:s1_i]
            band = sosfiltfilt(butter(2, [5.0, 15.0], btype="band", fs=FS_RAW, output="sos"), seg)
            energy = np.convolve(np.abs(np.diff(band, prepend=band[:1])), np.ones(30) / 30.0, mode="same")
            pks, _ = find_peaks(energy, distance=min_rr_samp, height=0.3 * np.percentile(energy, 99))
            hw = int(0.06 * FS_RAW)
            anchors = [
                s0_i + max(0, p - hw) + int(np.argmax(seg[max(0, p - hw) : min(len(seg), p + hw + 1)]))
                for p in pks
            ]
        else:
            continue

        if len(anchors) >= 2:
            diffs = np.diff(anchors)
            valid_d = diffs[(diffs >= min_rr_samp) & (diffs <= max_rr_samp)]
            rr_samples.extend(int(d) for d in valid_d)
        for a in anchors:
            if a - pre >= s0_i and a + post <= s1_i:
                beats.append(x[a - pre : a + post])

    if len(beats) < 3 or len(rr_samples) < 2:
        return None, None, len(beats), float("nan"), float("nan")

    beats_arr = np.stack(beats, axis=0)
    med_500 = np.median(beats_arr, axis=0)
    corrs = [np.corrcoef(b, med_500)[0, 1] for b in beats_arr if np.std(b) > 1e-6]
    qual = float(np.median(corrs)) if corrs else float("nan")
    rr_ms = float(np.median(rr_samples) * 1000.0 / FS_RAW)
    med_250 = resample_poly(med_500, 1, 2)
    iso = isolate_beat(med_250, rr_ms).astype(np.float32)
    return iso, med_250.astype(np.float32), len(beats), rr_ms, qual


def pair_usstdb_chronological(
    reg_df,
    valid_files: set[str] | dict[str, object],
) -> list[dict[str, str]]:
    """Pair USSTDB pre-exercise (rest) and post-squat recordings chronologically per participant.

    Each participant with exactly 2 valid recordings is ordered by `ecg_data_file` timestamp
    order (`pre_file < post_file`), never by heart rate, so participants whose heart rate did
    not increase after squats preserve their true experimental pre -> post direction.
    """
    valid_set = set(valid_files)
    sub = reg_df[reg_df["ecg_data_file"].astype(str).str.strip().isin(valid_set)].copy()
    sub["ecg_data_file"] = sub["ecg_data_file"].astype(str).str.strip()
    sub = sub.sort_values(["bed_number", "ecg_data_file"])
    pairs: list[dict[str, str]] = []
    for bid, grp in sub.groupby("bed_number", sort=True):
        if len(grp) != 2:
            continue
        pre_row, post_row = grp.iloc[0], grp.iloc[1]
        pairs.append(
            {
                "bed_number": str(bid),
                "sex": str(pre_row.get("sex", "")).strip(),
                "pre_file": str(pre_row["ecg_data_file"]),
                "post_file": str(post_row["ecg_data_file"]),
            }
        )
    return pairs
