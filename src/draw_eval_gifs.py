"""
draw_eval_gifs.py — Download evaluation results from remote server and create visualization GIFs.

This script downloads evaluation artifacts from a remote server (via SSH/SFTP),
then creates two MP4 videos:
  1. actions.mp4 - Shows Q-values for level1, level2, and selected actions
  2. VS_short.mp4 - Shows V1, V2 values and rewards over time

Usage:
    python src/draw_eval_gifs.py EVAL_FOLDER_NAME [options]
    
Arguments:
    EVAL_FOLDER_NAME - Name of the eval folder on remote server (e.g., Eval_2024-12-04_21:58:10_cosineFix2_try2.468102)
    
Options:
    --local-dir LOCAL_DIR     Local directory to download files (default: same as eval folder name)
    --server SERVER           Server SSH name/address (default: ui4.computing.kiae.ru)
    --username USERNAME       SSH username (default: aamore)
    --remote-path PATH        Remote project path (default: /home/users/aamore/rl_a3c_slurm/)
    --no-download             Skip download (use local files if they exist)
    --fps FPS                 FPS for output GIFs (default: 3)
    --start-idx START         Start frame index (default: 0)
    --stop-idx STOP           Stop frame index (default: 300, -1 for all)
    --window-size SIZE        Window size for value plots (default: 34)

Example:
    python src/draw_eval_gifs.py Eval_2026-03-29_00:21:09_PongNoFrameskip-v4 --remote-path /home/users/aamore/rl_a3c_pytorch/logs/eval/
"""

# import torch
# import copy
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
# import cv2
# import torch.nn as nn
import imageio
from tqdm import tqdm
import os
# import subprocess
# import sys
# import time
import argparse
from matplotlib import gridspec

# Optional paramiko import (only needed for remote downloads)
try:
    import paramiko
    HAS_PARAMIKO = True
except ImportError:
    HAS_PARAMIKO = False
    paramiko = None


DEFAULT_ACTION_PANELS = ['logits2', 'logits1', 'action']
MAX_ACTION_PANELS = 4

PONG_ACTIONS = ["noop", "fire", "right", "left", "rightfire", "leftfire"]
PACMAN_ACTIONS = [
    "noop", "up", "right", "left", "down",
    "upright", "upleft", "downright", "downleft",
]
ACTION_LEGENDS = {
    'pong': PONG_ACTIONS,
    'pacman': PACMAN_ACTIONS,
}

# Aliases -> canonical panel keys
PANEL_ALIASES = {
    'beta2': 'beta2',
    'option': 'option2',
    'option2': 'option2',
    'option2_played': 'option2',
    'action': 'action',
    'action_chosen': 'action',
    'logits1': 'logits1',
    'logits2': 'logits2',
    'q11': 'logits1',
    'q22': 'logits2',
    'beta_samples': 'beta_samples',
    'betas': 'betas',
    'beta_active': 'beta_active',
    'terminated1': 'terminated1',
    'terminated2': 'terminated2',
}


def _n_discrete_actions(data):
    """Number of level-1 actions from Q11s width, else max(action)+1."""
    Q_int = data.get('Q_int')
    if Q_int is not None and Q_int.ndim > 1 and Q_int.shape[1] > 0:
        return int(Q_int.shape[1])
    actions = data.get('action')
    if actions is not None and np.size(actions):
        return int(np.max(actions)) + 1
    return 0


def resolve_action_legend(n_actions, actions_arg='auto'):
    """Return n_actions labels. auto: 6=Pong, 9=MsPacman; extras are aN."""
    if n_actions <= 0:
        return []
    if actions_arg in ACTION_LEGENDS:
        names = list(ACTION_LEGENDS[actions_arg])
        source = actions_arg
    elif n_actions == len(PONG_ACTIONS):
        names = list(PONG_ACTIONS)
        source = 'pong (auto)'
    elif n_actions == len(PACMAN_ACTIONS):
        names = list(PACMAN_ACTIONS)
        source = 'pacman (auto)'
    else:
        names = []
        source = f'generic ({n_actions} actions)'
    legend = [names[i] if i < len(names) else f'a{i}' for i in range(n_actions)]
    print(f"[draw] Action legend ({source}): {legend}")
    return legend


def _as_col(arr):
    """Squeeze and reshape to (N, 1) for single-series panels.

    Args:
        arr: Array of one critic over time.

    Returns:
        Column array of shape (N, 1).
    """
    flat = np.squeeze(arr)
    if flat.ndim == 0:
        flat = flat.reshape(1)
    if flat.ndim == 1:
        return flat.reshape(-1, 1)
    return flat


def normalize_panel_names(panel_names):
    """Validate/normalize panel names; at most MAX_ACTION_PANELS."""
    if not panel_names:
        panel_names = list(DEFAULT_ACTION_PANELS)
    if len(panel_names) > MAX_ACTION_PANELS:
        raise ValueError(
            f"At most {MAX_ACTION_PANELS} panels allowed, got {len(panel_names)}: {panel_names}"
        )
    normalized = []
    unknown = []
    for name in panel_names:
        key = PANEL_ALIASES.get(name.lower().strip())
        if key is None:
            unknown.append(name)
        else:
            normalized.append(key)
    if unknown:
        available = ', '.join(sorted(set(PANEL_ALIASES.keys())))
        raise ValueError(
            f"Unknown panel name(s): {unknown}. Available: {available}"
        )
    return normalized


def build_available_panels(data, actions_arg='auto'):
    """Build a dict of panel_key -> panel_cfg from loaded eval arrays."""
    action_legend = resolve_action_legend(_n_discrete_actions(data), actions_arg)
    panels = {}

    Q_int = data.get('Q_int')
    Q_ext = data.get('Q_ext')
    actions = data.get('action')
    options = data.get('option')
    betas = data.get('betas')
    beta_active = data.get('beta_active')
    beta_samples = data.get('beta_samples')
    beta2 = data.get('beta2')
    terminated1 = data.get('terminated1')
    terminated2 = data.get('terminated2')

    if Q_int is not None:
        n_cols = Q_int.shape[1] if Q_int.ndim > 1 else 1
        panels['logits1'] = {
            'value': Q_int,
            'legend': action_legend[:n_cols] if action_legend else [f'a{i}' for i in range(n_cols)],
            'plot_columns': n_cols > 1,
            'title': 'logits1 (level1)',
        }
    if Q_ext is not None:
        panels['logits2'] = {
            'value': Q_ext,
            'legend': [f'opt{i}' for i in range(Q_ext.shape[1])],
            'plot_columns': True,
            'title': 'logits2 (level2)',
        }
    if options is not None:
        options_flat = _as_col(options)
        n_opts = int(np.max(options_flat)) + 1 if options_flat.size else 1
        panels['option2'] = {
            'value': options_flat,
            'legend': ['option'],
            'ylim': (-0.5, max(n_opts - 0.5, 0.5)),
            'plot_style': 'dots',
            'markersize': 7,
            'title': 'option2 (played)',
        }
    if actions is not None:
        actions_flat = _as_col(actions)
        n_acts = int(np.max(actions_flat)) + 1 if actions_flat.size else 1
        panels['action'] = {
            'value': actions_flat,
            'legend': ['action'],
            'ylim': (-0.5, max(n_acts - 0.5, 0.5)),
            'plot_style': 'dots',
            'markersize': 7,
            'title': 'action (chosen)',
        }
    if beta2 is not None:
        panels['beta2'] = {
            'value': _as_col(beta2),
            'legend': ['beta2'],
            'ylim': (0.0, 1.0),
            'plot_style': 'dots',
            'markersize': 6,
            'title': 'beta2',
        }
    elif beta_active is not None:
        # Older evals: only beta_active (== beta2 of current option)
        panels['beta2'] = {
            'value': _as_col(beta_active),
            'legend': ['beta2'],
            'ylim': (0.0, 1.0),
            'plot_style': 'dots',
            'markersize': 6,
            'title': 'beta2 (beta_active)',
        }
    if terminated1 is not None:
        panels['terminated1'] = {
            'value': _as_col(terminated1),
            'legend': ['terminated1'],
            'ylim': (-0.1, 1.1),
            'plot_style': 'dots',
            'markersize': 7,
            'title': 'terminated1',
        }
    if terminated2 is not None:
        panels['terminated2'] = {
            'value': _as_col(terminated2),
            'legend': ['terminated2'],
            'ylim': (-0.1, 1.1),
            'plot_style': 'dots',
            'markersize': 7,
            'title': 'terminated2',
        }
    if beta_samples is not None:
        panels['beta_samples'] = {
            'value': _as_col(beta_samples),
            'legend': ['terminate'],
            'ylim': (-0.1, 1.1),
            'plot_style': 'dots',
            'markersize': 7,
            'title': 'beta (sampled terminate)',
        }
        # Alias for older naming when terminated2 file is absent
        if 'terminated2' not in panels:
            panels['terminated2'] = dict(panels['beta_samples'])
            panels['terminated2']['title'] = 'terminated2 (beta_samples)'
    if betas is not None:
        beta_panel = {
            'value': betas,
            'legend': [f'opt{i}' for i in range(betas.shape[1])] if betas.ndim > 1 else ['beta'],
            'ylim': (0.0, 1.0),
            'plot_columns': betas.ndim > 1 and betas.shape[1] > 1,
            'plot_style': 'dots',
            'markersize': 5,
            'title': 'beta probabilities P(terminate | opt_i)',
        }
        if beta_active is not None:
            beta_panel['overlay'] = {
                'value': _as_col(beta_active).reshape(-1),
                'legend': ['beta_active (current option)'],
                'color': 'black',
                'plot_style': 'dots',
                'markersize': 8,
            }
        panels['betas'] = beta_panel
    if beta_active is not None:
        panels['beta_active'] = {
            'value': _as_col(beta_active),
            'legend': ['beta_active'],
            'ylim': (0.0, 1.0),
            'plot_style': 'dots',
            'markersize': 6,
            'title': 'beta_active P(terminate)',
        }

    return panels


def select_panels(available_panels, panel_names):
    """Pick requested panels in order; skip missing with a warning."""
    values_dict = {}
    for name in panel_names:
        if name not in available_panels:
            print(f"[draw] Warning: panel '{name}' not available in loaded data, skipping")
            continue
        cfg = dict(available_panels[name])
        title = cfg.pop('title', name)
        values_dict[title] = cfg
    return values_dict


def _critic_pair_panel(level1, level2, labels):
    """Stack two critic series into one plot panel.

    Args:
        level1: First series, or None.
        level2: Second series, or None.
        labels: Names for level 1 and level 2.

    Returns:
        Panel dict, or None when both series are missing.
    """
    columns = []
    legend = []
    if level1 is not None:
        columns.append(_as_col(level1))
        legend.append(labels[0])
    if level2 is not None:
        columns.append(_as_col(level2))
        legend.append(labels[1])
    if not columns:
        return None
    return {'value': np.hstack(columns), 'legend': legend}


def _option_panel(data):
    """Panel of the option index played at each step.

    Args:
        data: Loaded eval arrays. Uses ``option`` and, when present, ``Q_ext``.

    Returns:
        Panel dict, or None when the option series is missing.
    """
    options = data.get('option')
    if options is None:
        return None
    options_flat = _as_col(options)
    logits2 = data.get('Q_ext')
    if logits2 is not None and logits2.ndim > 1:
        n_options = logits2.shape[1]
    elif options_flat.size:
        n_options = int(np.max(options_flat)) + 1
    else:
        n_options = 1
    return {
        'value': options_flat,
        'legend': ['option'],
        'ylim': (-0.5, max(n_options - 0.5, 0.5)),
        'plot_style': 'dots',
        'markersize': 7,
    }


def _critic_values_dict(data):
    """Available intrinsic critics, external critics, played option and reward.

    Args:
        data: Loaded eval arrays.

    Returns:
        Ordered plot dict for ``VS_short``.
    """
    values_dict = {}
    intrinsic_panel = _critic_pair_panel(
        data.get('Vs_intrinsic'), data.get('Vs_intrinsic2'), ('V_int1', 'V_int2'),
    )
    external_panel = _critic_pair_panel(
        data.get('Vs'), data.get('Vs2'), ('V1', 'V2'),
    )
    option_panel = _option_panel(data)
    if intrinsic_panel is not None:
        values_dict['intrinsic'] = intrinsic_panel
    if external_panel is not None:
        values_dict['external'] = external_panel
    if option_panel is not None:
        values_dict['option'] = option_panel
    if data.get('rewards') is not None:
        values_dict['reward'] = {'value': data['rewards']}
    return values_dict


def draw_frames_with_info(values, images, experiment_title, start_idx=0, stop_idx=-1, WINDOWSIZE=34, pad=1):
    """
    Draw frames with overlaid value plots.
    
    values - dict{'value_name': {'value': array, 'legend': [...]}}
    images - list/array of frames (N, C, H, W) or (N, H, W, C)
    experiment_title - main title
    
    Returns list of images drawn with info.
    """
    stop_idx = len(images) if stop_idx < 0 else min(stop_idx, len(images))
    if start_idx >= stop_idx:
        return []

    # Create figure
    fig = plt.figure(figsize=(20, 20))
    fig.suptitle(experiment_title)
    fig.tight_layout(pad=pad)

    n_values = len(values.keys())
    gs = gridspec.GridSpec(n_values + 1, 5)

    axs = {}
    skip_v1_v2 = False
    
    for n_row in range(int(skip_v1_v2), n_values):
        value_name = list(values.keys())[n_row]
        axs[value_name] = plt.subplot(gs[n_row, :3])
        limits = values[value_name].get('ylim', (np.min(values[value_name]['value']),
                                                np.max(values[value_name]['value'])))
        axs[value_name].set_ylim(*limits)

    image_axs = plt.subplot(gs[0:n_values, 3:])

    # Start loop
    results = []
    for idx in tqdm(range(start_idx, stop_idx), desc="Drawing frames"):
        # Prepare indices for window
        start = max(0, idx - WINDOWSIZE // 2)
        end = idx + WINDOWSIZE // 2
        dotpos = (end - start) // 2
        if idx - WINDOWSIZE // 2 < 0:
            dotpos = idx

        # Plot values on axes
        for value_name in axs:
            panel = values[value_name]
            val_data = panel['value']
            axs[value_name].set_ylim(*panel.get('ylim', (np.min(val_data), np.max(val_data))))
            axs[value_name].set_title(value_name, fontstyle='italic')
            dots = panel.get('plot_style') == 'dots'
            axs[value_name].plot(val_data[start:end], marker='o' if dots else None,
                                 linestyle='None' if dots else '-', markersize=panel.get('markersize', 6))
            axs[value_name].axvline(x=dotpos, color='green')
            legend = panel.get('legend')
            overlay = panel.get('overlay')
            if overlay is not None:
                axs[value_name].plot(overlay['value'][start:end], 'o',
                                     color=overlay.get('color', 'black'),
                                     markersize=overlay.get('markersize', 8))
                legend = list(legend or []) + overlay.get('legend', ['overlay'])
            if legend is not None:
                axs[value_name].legend(legend, loc="lower right")

        # Plot image - handle different input formats
        img = images[idx]
        if len(img.shape) == 3:
            if img.shape[0] == 1:  # (1, H, W) - single channel
                img_display = img[0]
            elif img.shape[0] == 2:  # (2, H, W) - two channels, use first
                img_display = img[0]
            elif img.shape[0] == 3:  # (3, H, W) - RGB
                img_display = np.transpose(img, (1, 2, 0))
            elif img.shape[2] == 1:  # (H, W, 1) format
                img_display = img[:, :, 0]
            elif img.shape[2] in [2, 3, 4]:  # (H, W, C) format
                img_display = img  # Already in right format
            else:  # Unknown format, just use first channel
                img_display = img[0] if img.shape[0] < img.shape[2] else img[:, :, 0]
        elif len(img.shape) == 2:
            img_display = img
        else:
            img_display = img
            
        image_axs.imshow(img_display, cmap='gray' if len(img_display.shape) == 2 else None)

        # Add drawing to results
        fig.tight_layout(pad=pad)
        fig.canvas.draw()
        fig.canvas.flush_events()
        # Get RGB data from figure canvas (compatible with both old and new matplotlib)
        width, height = fig.canvas.get_width_height()
        if hasattr(fig.canvas, 'buffer_rgba'):
            # New matplotlib API - returns RGBA buffer
            buf = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8)
            buf = buf.reshape((height, width, 4))
            # Drop alpha channel to get RGB
            image_from_plot = buf[:, :, :3]
        elif hasattr(fig.canvas, 'tostring_rgb'):
            # Old matplotlib API
            image_from_plot = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
            image_from_plot = image_from_plot.reshape((height, width, 3))
        elif hasattr(fig.canvas, 'tostring_argb'):
            # Alternative old API - ARGB format
            buf = np.frombuffer(fig.canvas.tostring_argb(), dtype=np.uint8)
            buf = buf.reshape((height, width, 4))
            # Drop alpha channel (first channel in ARGB)
            image_from_plot = buf[:, :, 1:]
        else:
            raise RuntimeError("Cannot get RGB data from figure canvas")
        results.append(image_from_plot.copy())
        
        # Clear for the next frame - use cla() and remove all artists
        for value_name in axs:
            axs[value_name].cla()
        image_axs.cla()

    plt.close(fig)
    return results


def draw_frames_with_restored(images, restored_images, experiment_title, start_idx=0, stop_idx=-1, pad=1):
    """
    Draw original and restored frames side-by-side.
    """
    available_frames = min(len(images), len(restored_images))
    stop_idx = available_frames if stop_idx < 0 else min(stop_idx, available_frames)
    if start_idx >= stop_idx:
        return []

    fig = plt.figure(figsize=(14, 7))
    fig.suptitle(experiment_title)
    fig.tight_layout(pad=pad)

    gs = gridspec.GridSpec(1, 2)
    ax_orig = plt.subplot(gs[0, 0])
    ax_rest = plt.subplot(gs[0, 1])

    results = []
    for idx in tqdm(range(start_idx, stop_idx), desc="Drawing restored frames"):
        img = images[idx]
        rest = restored_images[idx]

        # Original image format handling
        if len(img.shape) == 3:
            if img.shape[0] == 1:
                img_display = img[0]
            elif img.shape[0] == 2:
                img_display = img[0]
            elif img.shape[0] == 3:
                img_display = np.transpose(img, (1, 2, 0))
            elif img.shape[2] == 1:
                img_display = img[:, :, 0]
            elif img.shape[2] in [2, 3, 4]:
                img_display = img
            else:
                img_display = img[0] if img.shape[0] < img.shape[2] else img[:, :, 0]
        else:
            img_display = img

        # Restored image format handling
        if len(rest.shape) == 3:
            if rest.shape[0] == 1:
                rest_display = rest[0]
            elif rest.shape[0] == 2:
                rest_display = rest[0]
            elif rest.shape[0] == 3:
                rest_display = np.transpose(rest, (1, 2, 0))
            elif rest.shape[2] == 1:
                rest_display = rest[:, :, 0]
            elif rest.shape[2] in [2, 3, 4]:
                rest_display = rest
            else:
                rest_display = rest[0] if rest.shape[0] < rest.shape[2] else rest[:, :, 0]
        else:
            rest_display = rest

        ax_orig.imshow(img_display, cmap='gray' if len(img_display.shape) == 2 else None)
        ax_orig.set_title("original")
        ax_orig.axis('off')

        ax_rest.imshow(rest_display, cmap='gray' if len(rest_display.shape) == 2 else None)
        ax_rest.set_title("x_restored")
        ax_rest.axis('off')

        fig.tight_layout(pad=pad)
        fig.canvas.draw()
        fig.canvas.flush_events()
        width, height = fig.canvas.get_width_height()
        if hasattr(fig.canvas, 'buffer_rgba'):
            buf = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8)
            buf = buf.reshape((height, width, 4))
            image_from_plot = buf[:, :, :3]
        elif hasattr(fig.canvas, 'tostring_rgb'):
            image_from_plot = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
            image_from_plot = image_from_plot.reshape((height, width, 3))
        elif hasattr(fig.canvas, 'tostring_argb'):
            buf = np.frombuffer(fig.canvas.tostring_argb(), dtype=np.uint8)
            buf = buf.reshape((height, width, 4))
            image_from_plot = buf[:, :, 1:]
        else:
            raise RuntimeError("Cannot get RGB data from figure canvas")

        results.append(image_from_plot.copy())
        ax_orig.cla()
        ax_rest.cla()

    plt.close(fig)
    return results


def download_eval_files(eval_folder, local_dir, server, username, remote_project_path, pkey_path="~/.ssh/id_rsa"):
    """
    Download evaluation files from remote server via SFTP.
    """
    if not HAS_PARAMIKO:
        print("[download] ERROR: paramiko is not installed. Cannot download from remote server.")
        print("[download] Install with: pip install paramiko")
        print("[download] Or use --no-download to process local files only.")
        return False
    
    print(f"[download] Connecting to {server} as {username}...")
    
    # Load private key
    pkey_path = os.path.expanduser(pkey_path)
    if not os.path.exists(pkey_path):
        print(f"[download] Warning: SSH key not found at {pkey_path}, trying default auth...")
        pkey = None
    else:
        try:
            pkey = paramiko.RSAKey.from_private_key(open(pkey_path))
        except Exception as e:
            print(f"[download] Could not load RSA key: {e}, trying default auth...")
            pkey = None
    
    # Connect via SSH
    ssh = paramiko.SSHClient()
    ssh.load_host_keys(os.path.expanduser(os.path.join("~", ".ssh", "known_hosts")))
    
    try:
        if pkey:
            ssh.connect(server, username=username, pkey=pkey,
                       look_for_keys=False, allow_agent=False,
                       disabled_algorithms={'pubkeys': ['rsa-sha2-512', 'rsa-sha2-256']})
        else:
            # Try with default auth
            ssh.connect(server, username=username)
    except Exception as e:
        print(f"[download] SSH connection failed: {e}")
        return False
    
    sftp = ssh.open_sftp()
    
    # List remote files
    remote_eval_path = f"{remote_project_path}/{eval_folder}"
    print(f"[download] Listing files in {remote_eval_path}...")
    
    try:
        all_filenames = sftp.listdir(remote_eval_path)
    except Exception as e:
        print(f"[download] Could not list remote directory: {e}")
        return False
    
    # Files we need to download (matching the old naming convention)
    needed_suffixes = [
        'Q11s.npy', 'Q22s.npy', 'Q21s.npy', 'aas.npy',
        'Frames_normalized_orig.npy', 'Vs.npy', 'Vs2.npy',
        'rewards.npy', 'gs2.npy', 'gs1.npy', 'ss.npy', 'ss2.npy',
        'x_restoreds.npy', 'oos.npy', 'Vs_intrinsic.npy', 'Vs_intrinsic2.npy',
        'beta_logits.npy', 'beta_active.npy', 'beta_samples.npy',
        'terminated1s.npy', 'terminated2s.npy', 'beta2s.npy', 'betas.npy',
    ]
    
    # Find files to download
    to_download = []
    for filename in all_filenames:
        for suffix in needed_suffixes:
            if filename.endswith(suffix):
                to_download.append(filename)
                break
    
    print(f"[download] Found {len(to_download)} files to download out of {len(all_filenames)} total files")
    
    # Create local directory
    try:
        os.makedirs(local_dir, exist_ok=True)
        print(f"[download] Local directory: {local_dir}")
    except Exception as e:
        print(f"[download] Error creating local directory: {e}")
        return False
    
    # Download files
    for filename in to_download:
        local_path = os.path.join(local_dir, filename)
        remote_path = f"{remote_eval_path}/{filename}"
        
        # Skip if already exists
        if os.path.exists(local_path):
            print(f"[download] Skipping {filename} (already exists)")
            continue
        
        try:
            print(f"[download] Downloading {filename}...")
            sftp.get(remote_path, local_path)
        except Exception as e:
            print(f"[download] Error downloading {filename}: {e}")
    
    sftp.close()
    ssh.close()
    print("[download] Download complete!")
    return True


def load_eval_data(eval_folder, local_dir):
    """
    Load evaluation data from local .npy files.
    """
    data = {}
    
    # Check if local directory exists
    if not os.path.exists(local_dir):
        # If eval_folder is a path, try using it directly
        if os.path.exists(eval_folder):
            local_dir = eval_folder
            print(f"[load] Using eval_folder as local_dir: {local_dir}")
        else:
            print(f"[load] ERROR: Directory not found: {local_dir}")
            return data
    
    all_files = os.listdir(local_dir)
    
    # Mapping from file suffixes to data keys
    suffix_to_key = {
        'oos.npy': 'option',
        'Vs_intrinsic2.npy': 'Vs_intrinsic2',
        'Vs_intrinsic.npy': 'Vs_intrinsic',
        'beta_logits.npy': 'beta_logits',
        'beta_active.npy': 'beta_active',
        'beta_samples.npy': 'beta_samples',
        'terminated1s.npy': 'terminated1',
        'terminated2s.npy': 'terminated2',
        'beta2s.npy': 'beta2',
        'betas.npy': 'betas',
        'Q11s.npy': 'Q_int',      # Level 1 logits (intrinsic/mixed)
        'Q22s.npy': 'Q_ext',      # Level 2 logits (extrinsic)
        'aas.npy': 'action',      # Selected actions
        'Vs.npy': 'Vs',           # Level 1 values
        'Vs2.npy': 'Vs2',         # Level 2 values
        'rewards.npy': 'rewards', # Rewards
        'Frames_normalized_orig.npy': 'frames',  # Normalized frames
        'ss.npy': 'ss',           # Level 1 features
        'ss2.npy': 'ss2',         # Level 2 features
        'x_restoreds.npy': 'x_restoreds',  # Oracle restored frames
    }
    
    for filename in all_files:
        for suffix, key in suffix_to_key.items():
            if filename.endswith(suffix):
                filepath = os.path.join(local_dir, filename)
                try:
                    loaded = np.load(filepath)
                    data[key] = loaded
                    print(f"[load] Loaded {key}: {loaded.shape} (from {filename})")
                except Exception as e:
                    print(f"[load] Could not load {filename}: {e}")
                break
    
    return data


def create_action_gif(data, eval_folder, local_dir, fps=3, start_idx=0, stop_idx=300,
                      window_size=34, panels=None, actions='auto'):
    """Write actions.mp4 with selected available action/logit/termination panels."""
    panel_names = normalize_panel_names(panels)
    available = build_available_panels(data, actions_arg=actions)
    values_dict = select_panels(available, panel_names)
    if not values_dict:
        print("[draw] No requested action panels available, skipping.")
        return

    dd = draw_frames_with_info(
        values_dict, data['frames'], f'{eval_folder} - Actions',
        start_idx=start_idx, stop_idx=stop_idx, WINDOWSIZE=window_size,
    )
    if not dd:
        print("[draw] No action frames in the requested range, skipping.")
        return
    dd = [frame[:1650] for frame in dd]
    output_path = os.path.join(local_dir, "actions.mp4")
    imageio.mimsave(output_path, dd, fps=fps)
    print(f"[draw] Saved actions: {output_path}")
    return output_path


def create_values_gif(data, eval_folder, local_dir, fps=3, start_idx=0, stop_idx=300, window_size=34):
    """Write VS_short.mp4 with available intrinsic/external critics, option and reward."""
    values_dict = _critic_values_dict(data)
    if not values_dict:
        print("[draw] No critic/reward panels available, skipping.")
        return

    dd = draw_frames_with_info(
        values_dict, data['frames'], f'{eval_folder} - Values',
        start_idx=start_idx, stop_idx=stop_idx, WINDOWSIZE=window_size,
    )
    if not dd:
        print("[draw] No value frames in the requested range, skipping.")
        return
    crop_below = 1750 if len(values_dict) > 2 else 1450
    dd = [frame[:crop_below] for frame in dd]
    output_path = os.path.join(local_dir, "VS_short.mp4")
    imageio.mimsave(output_path, dd, fps=fps)
    print(f"[draw] Saved values: {output_path}")
    return output_path


def create_restored_gif(data, eval_folder, local_dir, fps=3, start_idx=0, stop_idx=300):
    """
    Create side-by-side video for original and x_restored frames.
    """
    print("\n[draw] Creating x_restored visualization...")

    frames = data['frames']
    x_restoreds = data.get('x_restoreds', None)
    if x_restoreds is None:
        print("[draw] No x_restoreds found, skipping.")
        return
    if x_restoreds.shape[1:] != frames.shape[1:]:
        print("[draw] Oracle output is not image-shaped, skipping.")
        return

    dd = draw_frames_with_restored(
        frames,
        x_restoreds,
        f'{eval_folder} - x_restoreds',
        start_idx=start_idx,
        stop_idx=stop_idx,
    )
    if not dd:
        print("[draw] No restored frames in the requested range, skipping.")
        return

    output_path = os.path.join(local_dir, "x_restoreds.mp4")
    print(f"[draw] Saving to {output_path}")
    imageio.mimsave(output_path, dd, fps=fps)
    print(f"[draw] x_restoreds GIF saved!")
    del dd
    return output_path


def main():
    parser = argparse.ArgumentParser(
        description='Download eval results and create visualization GIFs',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Example:
    python src/draw_eval_gifs.py Eval_2024-12-04_21:58:10_cosineFix2_try2.468102
        """
    )
    parser.add_argument('eval_folder', help='Name of the eval folder on remote server')
    parser.add_argument('--local-dir', default=None,
                       help='Local directory to download files (default: same as eval folder name)')
    parser.add_argument('--server', default='ui4.computing.kiae.ru',
                       help='Server SSH name/address')
    parser.add_argument('--username', default='aamore',
                       help='SSH username')
    parser.add_argument('--remote-path', default='/home/users/aamore/rl_a3c_slurm/',
                       help='Remote project path where eval folders are located')
    parser.add_argument('--ssh-key', default='~/.ssh/id_rsa',
                       help='Path to SSH private key')
    parser.add_argument('--no-download', action='store_true',
                       help='Skip download (use local files if they exist)')
    parser.add_argument('--fps', type=int, default=3,
                       help='FPS for output videos (default: 3)')
    parser.add_argument('--start-idx', type=int, default=0,
                       help='Start frame index (default: 0)')
    parser.add_argument('--stop-idx', type=int, default=300,
                       help='Stop frame index (default: 300, -1 for all)')
    parser.add_argument('--window-size', type=int, default=34,
                       help='Window size for value plots (default: 34)')
    parser.add_argument('--actions', choices=['auto', 'pong', 'pacman'], default='auto',
                       help='Action labels for logits1 (default: auto)')
    parser.add_argument('--panels', nargs='+', default=None, metavar='PARAM',
                       help='Up to 4 action panels; default: available logits2, logits1, action')
    
    args = parser.parse_args()
    try:
        panel_names = normalize_panel_names(args.panels)
    except ValueError as error:
        parser.error(str(error))
    
    # Determine local directory
    local_dir = args.local_dir if args.local_dir else args.eval_folder
    
    print(f"="*60)
    print(f"Evaluation Folder: {args.eval_folder}")
    print(f"Local Directory: {local_dir}")
    print(f"="*60)
    
    # Download files if requested
    if not args.no_download:
        success = download_eval_files(
            args.eval_folder,
            local_dir,
            args.server,
            args.username,
            args.remote_path,
            args.ssh_key
        )
        if not success:
            print("[main] Download failed, but will try to use local files if available...")
    else:
        print("[main] Skipping download (--no-download specified)")
    
    # Load data
    data = load_eval_data(args.eval_folder, local_dir)
    
    if not data:
        print("[main] No data loaded! Exiting.")
        return
    
    if 'frames' not in data:
        print("[main] No frames data found! Cannot create GIFs.")
        return
    
    # Adjust stop_idx if -1 (meaning all frames)
    if args.stop_idx < 0:
        args.stop_idx = len(data['frames'])
    
    print(f"\n[main] Creating GIFs for frames {args.start_idx} to {args.stop_idx}")
    
    # Create GIFs
    output_paths = []
    try:
        output_path = create_action_gif(data, args.eval_folder, local_dir,
                         fps=args.fps, start_idx=args.start_idx, 
                         stop_idx=args.stop_idx, window_size=args.window_size,
                         panels=panel_names, actions=args.actions)
        if output_path is not None:
            output_paths.append(output_path)
    except Exception as e:
        print(f"[main] Error creating action GIF: {e}")
        import traceback
        traceback.print_exc()
    
    try:
        output_path = create_values_gif(data, args.eval_folder, local_dir,
                         fps=args.fps, start_idx=args.start_idx,
                         stop_idx=args.stop_idx, window_size=args.window_size)
        if output_path is not None:
            output_paths.append(output_path)
    except Exception as e:
        print(f"[main] Error creating values GIF: {e}")
        import traceback
        traceback.print_exc()

    try:
        output_path = create_restored_gif(
            data, args.eval_folder, local_dir,
            fps=args.fps, start_idx=args.start_idx, stop_idx=args.stop_idx
        )
        if output_path is not None:
            output_paths.append(output_path)
    except Exception as e:
        print(f"[main] Error creating x_restored GIF: {e}")
        import traceback
        traceback.print_exc()
    
    if output_paths:
        print("\n[main] Written videos:")
        for output_path in output_paths:
            print(f"  - {output_path}")
    else:
        print("\n[main] No visualization videos written.")


if __name__ == '__main__':
    main()
