import numpy as np
import os, sys, math, re, json
import matplotlib.pyplot as plt
import pandas as pd
import torch
import scipy.signal as signal
from pathlib import Path
import mne
from inspect import signature
import pandas as pd

from intanutil import intan_rhd as intan 
from pn.sig_proc import * 

def simple_align(data):
    amplifier_timing = data["amplifier_timing"]

    vx_t = data["cursor_timestamps"]
    vy_t = data["cursor_timestamps"]

    vx = data["dx"]
    vy = data["dy"]

    # 1. Find shared overlap between amp, vx, and vy
    start = max(amplifier_timing[0], vx_t[0], vy_t[0])
    end = min(amplifier_timing[-1], vx_t[-1], vy_t[-1])

    print("Overlap start:", start)
    print("Overlap end:", end)
    print("Overlap duration:", end - start)

    if end <= start:
        raise ValueError("No overlapping time range between amplifier, vx, and vy.")

    # 2. Trim amplifier to overlap
    amp_mask = (amplifier_timing >= start) & (amplifier_timing <= end)

    data["amplifier_data"] = data["amplifier_data"][:, amp_mask]
    amplifier_timing = amplifier_timing[amp_mask]
    data["amplifier_timing"] = amplifier_timing

    # 3. Align joystick to trimmed amplifier timing
    vx_upsampled = np.zeros(len(amplifier_timing), dtype=np.float32)
    # vx_valid_mask = (amplifier_timing >= vx_t[0]) & (amplifier_timing <= vx_t[-1])
    cur_vx_idx = 0
    for index, cur_timestamp in enumerate(amplifier_timing):
        # if not vx_valid_mask[index]:
        #     continue
        while (cur_vx_idx < len(vx_t) - 1 and vx_t[cur_vx_idx + 1] <= cur_timestamp):
            cur_vx_idx += 1
        vx_upsampled[index] = vx[cur_vx_idx]
    vy_upsampled = np.zeros(len(amplifier_timing), dtype=np.float32)
    # vy_valid_mask = (amplifier_timing >= vy_t[0]) & (amplifier_timing <= vy_t[-1])
    cur_vy_idx = 0
    for index, cur_timestamp in enumerate(amplifier_timing):
        # if not vy_valid_mask[index]:
        #     continue
        while (cur_vy_idx < len(vy_t) - 1 and vy_t[cur_vy_idx + 1] <= cur_timestamp):
            cur_vy_idx += 1
        vy_upsampled[index] = vy[cur_vy_idx]

    # 4. Save aligned outputs
    data["vx_upsampled"] = vx_upsampled
    data["vy_upsampled"] = vy_upsampled

    data["dx_upsampled"] = vx_upsampled
    data["dy_upsampled"] = vy_upsampled

    data["amplifier_data_aligned"] = data["amplifier_data"]
    data["aligned_time"] = amplifier_timing - amplifier_timing[0]

    print("Aligned amplifier:", data["amplifier_data"].shape)
    print("Aligned vx:", vx_upsampled.shape)
    print("Aligned vy:", vy_upsampled.shape)

    return data

def extract_cursor_data(
    path: str,
    position_field: str = "cursor_position",
    velocity_updates_only: bool = True,
) -> pd.DataFrame:
    """
    Parameters
    ----------
    path : str
        Path to the .jsonl file.
    position_field : {"mouse_position", "cursor_position"}
        Which logged position to use. In this log "cursor_position" is constant
        (1280, 1080) for every event, so "mouse_position" is the default.
    velocity_updates_only : bool
        True  -> one row per velocity update (ack / update_cursor_velocity).
        False -> one row per UI event; dx, dy are NaN where the event carries
                 no velocity.
 
    Returns
    -------
    DataFrame with columns:
        t       monotonic timestamp (seconds, as logged)
        t_rel   seconds since the first returned row
        x, y    position at that event
        dx, dy  velocity (vx, vy from the update_cursor_velocity command)
        event   inner event type (ack, screen_start, ...)
    """
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("type") != "event":
                continue
            data = rec["data"]
            pos = data.get(position_field)
            orig = data.get("extra").get("original")
            if orig is None: 
                continue
            if not (orig.get("command") == "update_cursor_velocity"):
                continue

 
            rows.append({
                "t": rec["monotonic_timestamp"],
                "x": pos.get("x", np.nan),
                "y": pos.get("y", np.nan),
                "dx": orig.get("config").get("vx", np.nan), 
                "dy": orig.get("config").get("vy", np.nan),
            })
 
    df = pd.DataFrame(rows).sort_values("t", kind="stable").reset_index(drop=True)
    return df
 
def load_nsr105005_20khz(trial_root):
    """
    Load already-downsampled 1 kHz Intan data + joystick Vx/Vy/XY data.
    This avoids loading raw 20 kHz amplifier.dat.
    """

    rhd_data = intan.read_data(
        trial_root + "/info.rhd",
        dat=False,
        rescale_to_voltage=False,
    )

    n_channels = len(rhd_data["amplifier_channels"])

    # ------------------------------------------------------
    # Load 20 kHz amplifier data
    # ------------------------------------------------------
    amp_path = os.path.join(trial_root, "amplifier.dat")
    time_path = os.path.join(trial_root, "time.dat")
    start_path = os.path.join(trial_root, "monotonic_timestamp")

    raw_amp = np.memmap(amp_path, dtype=np.int16, mode="r")

    remainder = raw_amp.size % n_channels

    if remainder != 0:
        print(
            f"WARNING: raw_amp size {raw_amp.size} is not divisible by "
            f"n_channels={n_channels}. Dropping last {remainder} values."
        )

    usable_size = raw_amp.size - remainder
    n_samples = usable_size // n_channels

    raw_amp = raw_amp[:usable_size]

    # File was saved sample-major: samples × channels
    amplifier_data = raw_amp.reshape(n_samples, n_channels).T.astype(np.float32)

    amplifier_timing = np.fromfile(time_path, dtype=np.int32)
    monotonic_timestamp = np.loadtxt(start_path)

    # Require exact match between amplifier data and timing.
    if amplifier_data.shape[1] != len(amplifier_timing):
        raise ValueError(
            f"Mismatch: amplifier has {amplifier_data.shape[1]} samples, "
            f"but timing has {len(amplifier_timing)} samples."
        )

    fs = 20000

    amplifier_timing = amplifier_timing / fs + monotonic_timestamp

    print("\n===== 1 KHZ AMPLIFIER DATA CHECK =====")
    print("amp_path:", amp_path)
    print("time_path:", time_path)
    print("n_channels:", n_channels)
    print("amplifier_data shape:", amplifier_data.shape)
    print("amplifier_timing shape:", amplifier_timing.shape)
    print("fs:", fs)
    print("duration seconds:", amplifier_timing[-1] - amplifier_timing[0])
    print("amplifier duration if 1kHz:", amplifier_data.shape[1] / fs)
    print("=====================================\n")

    # ------------------------------------------------------
    # Load position information
    # ------------------------------------------------------
    try:
        df = extract_cursor_data(os.path.join(trial_root, "task_ui_events.jsonl"))

    except:
        print("Error with curosr info", e)
    #----------------------    
    data = {
        "amplifier_data": amplifier_data,
        "amplifier_timing": amplifier_timing,

        "cursor_timestamps": df["t"].to_numpy(),
        "x": df["x"].to_numpy(),
        "y": df["y"].to_numpy(),
        "dx": df["dx"].to_numpy(),
        "dy": df["dy"].to_numpy(),

        "fs": fs,
    }

    return data

def load_bad_channel_indices_xlsx(path_xlsx, thresh_ohm=4_000_000):
    df = pd.read_csv(path_xlsx)
    imp_col = [c for c in df.columns if "impedance" in c.lower() and "ohm" in c.lower()][0]
    chan_col = [c for c in df.columns if "channel number" in c.lower()][0]
    port_col = [c for c in df.columns if c.lower().startswith("port")][0]

    def port_to_block(port_str):
        m = re.search(r"Port\s*([A-H])", str(port_str), re.I)
        return (ord(m.group(1).upper()) - ord("A")) if m else None

    def channel_in_port(ch_str):
        m = re.search(r"[A-H]-(\d+)", str(ch_str), re.I)
        return int(m.group(1)) if m else None

    blk = df[port_col].apply(port_to_block)
    ch  = df[chan_col].apply(channel_in_port)
    idx0 = blk*128 + ch
    bad  = df[imp_col] > thresh_ohm
    bad_idx = sorted(idx0[bad].dropna().astype(int).tolist())
    return bad_idx

def zero_high_imp_channels(PARAMETERS, data):
    bad_idx_list = load_bad_channel_indices_xlsx(PARAMETERS['imp_file'], PARAMETERS['imp_thresh_ohm'])
    _,T = np.shape(data['amplifier_data'])
    data['amplifier_data'][bad_idx_list] = np.zeros((len(bad_idx_list), T))

def filter_motion_data(PARAMETERS, data):
    # TODO: deal with constants
    cutoff_frequency = PARAMETERS['cutoff_frequency']  # Hz
    fs = data['fs']
    
    dx_windowed = block_moving_average(data['dx_upsampled'], 1000)
    dy_windowed = block_moving_average(data['dy_upsampled'], 1000)
    
    data['dx_filtered'] = lowpass_filter_scipy(dx_windowed, cutoff_frequency, fs)
    data['dy_filtered'] = lowpass_filter_scipy(dy_windowed, cutoff_frequency, fs)

def separate_trials_velocity(data, up_thrsh = 0.006, down_thrsh = 0.004, trial_time_s = 4, base_time_s = 0.4):
    #TODO: deal with constants
    
    fs = data["fs"]
    
    filt_zero = np.abs(data['dx_filtered'])+np.abs(data['dy_filtered'])
    
    trial_state = "rest"

    trial_time = int(trial_time_s*fs)
    baseline_time = int(base_time_s*fs)
    
    start_idxs = []
    end_idxs = []
    
    t = 0
    while (t < len(filt_zero)):
        match trial_state:
            case "rest":
                if (filt_zero[t] > up_thrsh):
                    start_idxs.append(t-baseline_time)
                    trial_state = "moving"
                    t += 100
                else:
                    t += 1
            case "moving":
                if(filt_zero[t] < down_thrsh):
                    end_idxs.append(t)
                    trial_state = "rest"
                    t += 100
                else:
                    t+=1
            case _:
                print("invalid state")
    start_idxs = np.asarray(start_idxs, dtype = "int")
    end_idxs = np.asarray(end_idxs)
    
    #start_idxs = start_idxs[4:]
    #end_idxs = end_idxs[4:]
    
    too_long = np.where((end_idxs-start_idxs) > trial_time) 
    
    start_idxs = np.delete(start_idxs, too_long)
    end_idxs = np.delete(end_idxs, too_long)
    
    too_short = np.where((end_idxs-start_idxs)/fs < 2)
    start_idxs = np.delete(start_idxs, too_short)
    end_idxs = np.delete(end_idxs, too_short)
    
    print(f'Discarded {len(too_long)} tasks for being too long')
    print(f'Discarded {len(too_short)} tasks for being short')
    start_idxs = start_idxs - baseline_time

    ## really this can be combined with the previous one 
    trial_lens = []
    
    trial_list = []
    for i in range(len(start_idxs)):
        s = start_idxs[i]
        e = end_idxs[i]
        num_electrodes, _ = np.shape( data['amplifier_data_aligned']  )
        zero_padding = int(trial_time + baseline_time - (e-s) )
    
        padded_amp_data = data['amplifier_data_aligned'][:,s:s+int(4*fs)]
    
        trial_list.append( Trial( np.transpose(data['amplifier_data_aligned'][:,s:s+int(baseline_time-0.1)]),  # baseline ecog -- for now we're just taking one for all trials in file
                                 np.hstack([ data['x_upsampled'][s:e], np.nan*np.ones(zero_padding)])  , # x pos
                                 np.hstack([ data['y_upsampled'][s:e], np.nan*np.ones(zero_padding)]), # y pos
                                 np.hstack([ data['vx_upsampled'][s:e], np.nan*np.ones(zero_padding)]),  # dx
                                 np.hstack([ data['vy_upsampled'][s:e], np.nan*np.ones(zero_padding)]),
                                 np.transpose(padded_amp_data), 
                                 0,       # trial_type, I don't think this gets used either
                                 fs 
                                )
                            )
        trial_list[-1].set_id(i)
        trial_lens.append(e-s)
    return trial_list

class Trial():
    def __init__(self,becog, ax, ay, adx, ady, aecog, trial_type,fs):
        self.active_x = ax
        self.active_y = ay
        self.active_dx = adx
        self.active_dy = ady
        self.active_ecog = aecog

        self.baseline_ecog = becog
        self.trial_type = trial_type
        self.features = {}
        self.labels = {}
        self.fs = fs
        self.filt_data = None
        self.trial_id = None
    def add_features(self, features, feature_label):
        self.features[feature_label] = features
    def add_labels(self, labels, label_name):
        self.labels[label_name] = labels
    def set_filt_data(self,data):
        self.filt_data = data
    def set_id(self, id):
        self.trial_id = id

def extract_ssep_basic(PARAMETERS, trial):
    trial.active_ecog = butter_bandpass_filter(trial.active_ecog, [4,300], fs=20000, order=5)
    trial.baseline_ecog = butter_bandpass_filter(trial.active_ecog, [4,300], fs=20000, order=5)
    
    data_window = np.array((0,100)).astype(int)
    data_window *= int(Fs_raw/1000)
    amp_trial = np.zeros((200, 1024, int((data_window[1]-data_window[0]))))
    count = 0 # Using count instead of enumerate here, in case you want to add critera for rejecting individual trials 
    for t in tqdm(trig[:200]):
        amp_trial[count, selected_chs, :] = neural_bp[selected_chs,t+data_window[0]:t+data_window[1]]
        count += 1
    ssep = np.mean(amp_trial,axis=0)
    trial.add_features(ssep, 'ssep')