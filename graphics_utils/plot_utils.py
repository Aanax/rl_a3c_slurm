import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

import datetime
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory


def _decorate_plot(ax, comment, horizontal_grid):
    if horizontal_grid:
        ax.set_axisbelow(True)
        ax.xaxis.grid(False, which="both")
        ax.yaxis.grid(False, which="minor")
        ax.yaxis.grid(True, which="major", color="#DCE2E8", linewidth=0.8)
    if comment is not None:
        fig = ax.figure
        footer = next((text for text in fig.texts
                       if text.get_gid() == "plot-utils-comment"), None)
        if footer is None:
            footer = fig.text(0, 0, comment, ha="left", va="bottom",
                              fontsize=11, color="#475569", gid="plot-utils-comment")
        else:
            footer.set_text(comment)
        fig.canvas.draw()
        padding = 8 * fig.dpi / 72
        height = fig.bbox.height
        bottom = (footer.get_window_extent().height + 2 * padding) / height
        fig.tight_layout(rect=(0, bottom, 1, 1))
        footer.set_position((fig.subplotpars.left, padding / height))

def get_log_df(logname):
    """
    get df from logfile
    """
    log_file = open(logname)
    lines = log_file.readlines()
    #print("Got ",len(lines)," lines total")
    log_file.close()
    
    #train_start_line = 19 + 2
    for l in range(len(lines)):
        if "Time" in lines[l]:
            train_start_line = l
            break
    else:
        train_start_line = len(lines)
    
    columns = ['Date','Server_time','runtime_h','runtime_m','runtime_s','episode_reward','episode_length','reward_mean','frames_total']
    df = pd.DataFrame(columns = columns)
    #print(df)
    for line_num in range(train_start_line,len(lines)):
        if len(lines[line_num].strip()):
            vals = np.array(lines[line_num].replace(',','').strip().split(' '))
            # print("---")
            # print(vals)
            df =df.append(pd.DataFrame([vals[[0,1,4,5,6,9,12,15,17]]], columns=columns))
        
    df['episode_reward'] = df['episode_reward'].astype(float)
    df['episode_length'] = df['episode_length'].astype(int)
    df['reward_mean'] = df['reward_mean'].astype(float)
    df['frames_total'] = df['frames_total'].astype(int)
    df['server_time'] = df['Date']+' '+df['Server_time'].str.slice(start=0, stop=-3)
    df['server_time'] = pd.to_datetime(df['server_time'])
    df.drop(['Date','Server_time'],axis=1,inplace=True)
    df['total_run_time'] = df['runtime_h'].str.slice(stop=-1)+':'+df['runtime_m'].str.slice(stop=-1)+':'+df['runtime_s'].str.slice(stop=-1)
    df['total_run_time'] = pd.to_timedelta(df['total_run_time'])
    df.drop(['runtime_h','runtime_m','runtime_s'],axis=1,inplace=True)
    df["reward_mean_10"] = df["episode_reward"].rolling(10).mean()
    
    return df


def get_log_len(logname):
    log_file = open(logname)
    lenfile = sum(1 for line in log_file)
    #print("Got ",len(lines)," lines total")
    log_file.close()
    return lenfile
def get_log_offset(logname):
    """
    how many lines to skip from start. containing exp info.
    can vary in different veersions
    """
    log_file = open(logname)
    i=0
    line = ''
    while not "Time" in line:
        line = log_file.readline()
        i+=1
    log_file.close()
    return i


def get_mean_stats_df(logs_folder):
#     logs_folder = "./logs/trunc/"
    log_dfs = []
    min_len = 10000000
    for logname in os.listdir(logs_folder):
        if not logname.startswith("."):
            log_len = get_log_len(logs_folder+logname)
            print("log ",logname," len ",log_len)
            if log_len<min_len:
                min_len = log_len

    offset = get_log_offset(logs_folder+logname)
    min_len -= offset
    dfs = []
    for logname in os.listdir(logs_folder):
        if not logname.startswith("."):
            log_df = get_log_df(logs_folder+logname)[:min_len].drop(["server_time"],axis=1)
            print("log ",logname," df len ",len(log_df))
            dfs.append(log_df)
            log_dfs.append(log_df.values)
    columns = log_df.columns
    arr = np.array(log_dfs)
    new_values = arr.mean(axis = 0)
    df = pd.DataFrame(new_values, columns = columns)
    return df, dfs


# from scipy.interpolate import interp1d
# def get_mean_interpolated_stats_df(logs_folder, target_value = "reward_mean_10", num_points=500, default_r=-21):
# #     logs_folder = "./logs/trunc/"
#     interp_funcs = []
#     min_len = 10000000
#     for logname in os.listdir(logs_folder):
#         if not logname.startswith("."):
#             log_len = get_log_len(logs_folder+logname)
#             print("got log of len", log_len)
#             if log_len<min_len:
#                 min_len = log_len
                
#     print("Minimal log len",min_len)

#     offset = get_log_offset(logs_folder+logname)
#     print("And offset is ", offset)
#     min_len -= offset
#     print("So final min_len is", min_len)
#     dfs = []
#     max_num_frames = 0
#     min_num_frames = np.inf
#     for logname in os.listdir(logs_folder):
#         if not logname.startswith("."):
#             log_df = get_log_df(logs_folder+logname)[:min_len].drop(["server_time"],axis=1)
#             print("got df of len(log_df)= ", len(log_df))
#             dfs.append(log_df)
#             list_frames = list(log_df["frames_total"])
#             last_num_frames = list_frames[-1]
#             first_num_frames = list_frames[0]
#             if last_num_frames>max_num_frames:
#                 max_num_frames = last_num_frames
#             if first_num_frames<min_num_frames:
#                 min_num_frames = first_num_frames
#             interp_funcs.append(interp1d(list_frames, list(log_df[target_value].fillna(default_r)),fill_value="extrapolate"))
#     #print(interp_funcs[0]._check_bounds(0))
#     print(min_num_frames," to ", max_num_frames)
#     new_x = np.linspace(min_num_frames, max_num_frames, num_points)
#     new_y = []
#     for x in new_x:
#         new_y.append(np.mean([f(x) for f in interp_funcs]))
        
#     return new_x,new_y, dfs, list_frames

def draw_mean_and_runs(mean, runs, n_tests = 500, col = "red", alpha=0.25, ax = None, label="unknown", comment=None, horizontal_grid=False):
    if ax is None:
        _, ax = plt.subplots(figsize=(20, 10))
    selected = mean[:n_tests]
    ax.plot(selected["frames_total"], selected["reward_mean_10"],
            lw=4, color=col, label=label)
    for run in runs:
        selected = run[:n_tests]
        ax.plot(selected["frames_total"], selected["reward_mean_10"],
                lw=4, alpha=alpha, color=col, label='_nolegend_')
    ax.tick_params(axis="both", which="both", labelsize=20)
    ax.set_xlabel('frames_total', fontsize=22)
    ax.set_ylabel('mean_reward_10', fontsize=22)
    _decorate_plot(ax, comment, horizontal_grid)
    return ax


def remove_short_logs(logs_folder, min_len=50):
    listdir = [i for i in os.listdir(logs_folder) if (not os.path.isdir(logs_folder+i))]
    
    for logname in listdir:
        if not logname.startswith("."):
            log_len = get_log_len(logs_folder+logname)
            print(log_len)
            if log_len<min_len:
                print("removing ",logs_folder+logname)
                os.remove(logs_folder+logname)

from scipy.interpolate import interp1d


def _interpolated_stats(dfs, target_value, num_points, default_r, start, stop):
    interp_funcs = [interp1d(df["frames_total"], df[target_value].fillna(default_r),
                             fill_value="extrapolate") for df in dfs]
    new_x = np.linspace(start, stop, num_points)
    new_y = [np.mean([function(x) for function in interp_funcs]) for x in new_x]
    runs = [[function(x) for x in new_x] for function in interp_funcs]
    return new_x, new_y, runs, interp_funcs


def get_mean_interpolated_stats_df(logs_folder, target_value = "reward_mean_10", num_points=500, default_r=-21, verbose=2,
                                  min_frames_in_log_to_use_it=900000):
    """
    list all fines in logs_dir
    get length of minimal log (in lines!)
    get offset (in log startinig lines there are hyperparams description)
    get df for each logfile
    interpolate continous line MEAN10REWARD(num_frames) from min_start_frames to max_end_frames
    get mean from all runs' interpolated funcions
    """
    
#     logs_folder = "./logs/trunc/"
    interp_funcs = []
    min_len = 10000000
    if verbose==2:
        print("verbose ", verbose)
    
    listdir = [i for i in os.listdir(logs_folder) if (not os.path.isdir(logs_folder+i))]
    print("num of logs in folder ", len(listdir), flush=True)
    
    for logname in listdir:
        if "log" in logname:
            log_len = get_log_len(logs_folder+logname)
            if verbose==2:
                print("log_len ",log_len)
            if log_len<min_len:
                min_len = log_len
            last_log_logname = logname
    if verbose==2:
        print("Minimal log len",min_len)
    offset = get_log_offset(logs_folder+last_log_logname)
    min_len -= offset
    if verbose==2:
        print("So final min_len is", min_len)
    dfs = []
    max_num_frames = np.inf
    min_num_frames = np.inf
    for logname in listdir:
        if "log" in logname:
            if True:
                log_df = get_log_df(logs_folder+logname).drop(["server_time"],axis=1) #[:min_len]
                if verbose==2:
                    print("Got log df len ",len(log_df))

                list_frames = list(log_df["frames_total"])
                last_num_frames = list_frames[-1]

                if last_num_frames >=min_frames_in_log_to_use_it:
                    dfs.append(log_df)
                else:
                    continue
                if verbose==2:
                    print("Got last framenum ", last_num_frames)
                first_num_frames = list_frames[0]
                if verbose==2:
                    print("Got first framenum ", first_num_frames)
                if last_num_frames<max_num_frames:
                    max_num_frames = last_num_frames
                if first_num_frames<min_num_frames:
                    min_num_frames = first_num_frames
    #print(interp_funcs[0]._check_bounds(0))
    
#     #get original stds ### THEY DONT MATCH BY X! ASYNC. DIFFERENT TIMES
#     stds = np.std(np.array([df[target_value].fillna(default_r) for df in dfs]), axis=0)
#     print("Len orig stds ", len(stds))
#     #build interpolated stds
    
    
    
    
    if verbose>0:
        print("X from ", min_num_frames," to ", max_num_frames)
    return _interpolated_stats(dfs, target_value, num_points, default_r,
                               min_num_frames, max_num_frames)


def get_available_interpolated_stats_df(logs_folder):
    """Load ready Pong logs, retaining the dated-series interpolation grid."""
    ready_logs, first_frames, last_frames = [], [], []
    for log_path in sorted(Path(logs_folder).glob('PongNoFrameskip-v4_log_*')):
        if not log_path.is_file():
            continue
        with log_path.open() as log_file:
            if sum('Time' in line for line in log_file) < 2:
                continue
        log_df = get_log_df(str(log_path))
        frames = log_df['frames_total'].to_numpy()
        if len(frames) < 2 or not np.isfinite(frames).all() or frames[-1] <= frames[0]:
            continue
        ready_logs.append(log_path)
        first_frames.append(frames[0])
        last_frames.append(frames[-1])
    if not ready_logs:
        print(f'{logs_folder}: нет готовых reward-логов (0/10).')
        return None
    with TemporaryDirectory(prefix='a3c_plot_') as ready_folder:
        for log_path in ready_logs:
            Path(ready_folder, log_path.name).symlink_to(log_path.resolve())
        new_x, new_y, runs, _ = get_mean_interpolated_stats_df(
            ready_folder + '/', verbose=1, min_frames_in_log_to_use_it=0, default_r=np.nan,
        )
    observed = (new_x >= max(first_frames)) & (new_x <= min(last_frames))
    if np.count_nonzero(observed) < 2:
        print(f'{logs_folder}: пока нет общего диапазона для {len(ready_logs)}/10 логов.')
        return None
    print(f'{logs_folder}: включено {len(ready_logs)}/10 логов.')
    return new_x[observed], np.asarray(new_y)[observed], np.asarray(runs)[:, observed]


class NoCommonFrameRangeError(ValueError):
    """Ready runs have no common observed interval for comparison."""


def get_observed_interpolated_stats_df(log_paths, num_points=700, ready_only=False):
    """Interpolate explicit Pong logs on their shared complete-window support.

    Keep the last ten-test mean at duplicate frame counts. Missing windows
    are excluded, and interpolation remains within every run's observations.
    ready_only skips absent/short logs and returns None if none are ready.
    """
    paths = [Path(path) for path in log_paths]
    if not paths or len({path.resolve() for path in paths}) != len(paths):
        raise ValueError('Expected distinct input logs')
    if num_points < 2:
        raise ValueError('num_points must be at least two')
    dfs = []
    for path in paths:
        if ready_only and not path.is_file():
            continue
        df = get_log_df(str(path))
        frames = df['frames_total'].to_numpy()
        rewards = df['episode_reward'].to_numpy()
        if (not np.isfinite(frames).all() or (frames < 0).any()
                or (np.diff(frames) < 0).any()):
            raise ValueError(f'{path}: invalid or decreasing frame counts')
        if not np.isfinite(rewards).all() or ((rewards < -21) | (rewards > 21)).any():
            raise ValueError(f'{path}: invalid Pong rewards')
        df = df.dropna(subset=['reward_mean_10']).drop_duplicates('frames_total', keep='last')
        if len(df) < 2:
            if ready_only:
                continue
            raise ValueError(f'{path}: need two distinct complete-window frame counts')
        dfs.append(df)
    if not dfs:
        return None
    start = max(df['frames_total'].iloc[0] for df in dfs)
    stop = min(df['frames_total'].iloc[-1] for df in dfs)
    if stop <= start:
        raise NoCommonFrameRangeError('Runs have no shared complete-window interval')
    return _interpolated_stats(dfs, 'reward_mean_10', num_points, np.nan, start, stop)


def draw_mean_with_std(mean, runs, new_x, n_tests = 500, col = "red", alpha=0.25, ax = None, label="unknown", rus=False, linestyle='solid', comment=None, horizontal_grid=False):
    """
    draw mean with std zone
    """
    
    n_frames = n_tests
    if ax is None:
        plt.figure(figsize=(20,10))
        ax=plt.gca()
        ax.plot(new_x, mean, lw=3, color=col, label=label, linestyle=linestyle)
    else:
        ax.plot(new_x,mean, lw=3, color=col,label=label, linestyle=linestyle)
        alpha=0.2
#     stds=[]
#     for dotnum in range(len(new_x)):
#         stds.append(np.std([run[dotmun] for run in runs]))
    
    stds = np.std(runs, axis=0)
    
    #plot stds
    ax.fill_between(new_x, mean-stds, mean+stds, color=col, alpha=alpha)
    
    if rus:
        plt.xlabel('Общее число кадров', fontsize=24)
        plt.ylabel('Средняя награда за последние 10 тестов', fontsize=24)
    else:
        plt.xlabel('frames_total', fontsize=24)
        plt.ylabel('mean_reward_10', fontsize=24)
        
    
    _decorate_plot(ax, comment, horizontal_grid)
    return ax



def draw_meanIntep_and_runs(mean, runs, new_x, n_tests = 500, col = "red", alpha=0.25, ax = None, label="unknown", linestyle='solid', comment=None, horizontal_grid=False):
    """
    Main draw function.
    create new axis if not already
    plot mean at new_x with bold color
    and runs at new_x with non zero opacity
    """
    
    #plt.figure(figsize=(20,20))
    n_frames = n_tests
    if ax is None:
        plt.figure(figsize=(200,100))
        ax=plt.gca()
        ax.plot(new_x, mean, lw=3, color=col, label=label, linestyle=linestyle)#, ax=ax)
        #mean[:n_frames].plot(x="frames_total", y="reward_mean_10", figsize=(20,10), lw=4,legend=False,color=col, fontsize=20, label=label)
    else:
        ax.plot(new_x,mean, lw=3, color=col,label=label, linestyle=linestyle)#,ax=ax)
        #mean[:n_frames].p, lot(x="frames_total", y="reward_mean_10", ax=ax, figsize=(20,10), lw=4,legend=False,color=col, fontsize=20, label=label)
    for run in runs:
        ax.plot(new_x, run, lw=3,
                alpha=alpha,color=col, label='_nolegend_')
        #run[:n_frames].plot(x="frames_total", y="reward_mean_10", ax=ax, lw=4, legend=False, alpha=alpha,color=col, fontsize=20, label='_nolegend_')

    #plt.legend(labels = ["base","star","starTA","Starv1"],loc="lower_right", prop={'size': 26})
    plt.xlabel('frames_total', fontsize=22)
    plt.ylabel('mean_reward_10', fontsize=22)
    _decorate_plot(ax, comment, horizontal_grid)
    return ax

def draw_meanIntep_with_colored_runs(mean, runs, new_x, n_tests=None, 
                                     colormap='rainbow', alpha=0.7, 
                                     ax=None, label="mean", linestyle='solid',
                                     linewidth_mean=3, linewidth_runs=2,
                                     randomize_colors=False, seed=None, comment=None,
                                     horizontal_grid=False):
    """
    Draw interpolated mean and individual runs with unique colors.
    
    Parameters:
    -----------
    mean : array-like
        Mean values to plot
    runs : list of array-like
        List of individual runs
    new_x : array-like
        X values (typically frames_total)
    n_tests : int or None
        Number of points to plot (if None, plot all)
    colormap : str or matplotlib colormap
        Colormap to use for individual runs
        Options: 'rainbow', 'viridis', 'plasma', 'tab10', 'Set3', etc.
    alpha : float
        Transparency for individual runs
    ax : matplotlib axis or None
        Axis to plot on
    label : str
        Label for the mean line
    linestyle : str
        Line style for mean and runs
    linewidth_mean : float
        Line width for mean
    linewidth_runs : float
        Line width for individual runs
    randomize_colors : bool
        If True, randomize color order
    seed : int or None
        Random seed for reproducibility
    
    Returns:
    --------
    matplotlib axis
    """
    
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.cm import get_cmap
    
    # Limit number of points if specified
    if n_tests is not None:
        indices = np.linspace(0, len(new_x)-1, min(n_tests, len(new_x)), dtype=int)
        new_x_plot = new_x[indices]
        mean_plot = mean[indices]
        runs_plot = [run[indices] for run in runs]
    else:
        new_x_plot = new_x
        mean_plot = mean
        runs_plot = runs
    
    # Create figure if no axis provided
    if ax is None:
        fig, ax = plt.subplots(figsize=(15, 8))
    
    # Get colormap
    if isinstance(colormap, str):
        cmap = get_cmap(colormap)
    else:
        cmap = colormap
    
    # Generate colors for each run
    n_runs = len(runs_plot)
    
    if colormap in ['tab10', 'tab20', 'Set1', 'Set2', 'Set3']:
        # For discrete colormaps
        colors = [cmap(i % cmap.N) for i in range(n_runs)]
    else:
        # For continuous colormaps
        color_indices = np.linspace(0, 1, n_runs)
        if randomize_colors and seed is not None:
            np.random.seed(seed)
            np.random.shuffle(color_indices)
        elif randomize_colors:
            np.random.shuffle(color_indices)
        colors = [cmap(idx) for idx in color_indices]
    
    # Plot individual runs with unique colors
    for i, (run, color) in enumerate(zip(runs_plot, colors)):
        ax.plot(new_x_plot, run, 
                lw=linewidth_runs, 
                alpha=alpha, 
                color=color, 
                label=f'Run {i+1}' if n_runs <= 10 else '_nolegend_',
                linestyle=linestyle)
    
    # Plot mean with bold black line
    ax.plot(new_x_plot, mean_plot, 
            lw=linewidth_mean, 
            color='black', 
            label=label,
            linestyle=linestyle)
    
    # Add legend if we have few runs
    if n_runs <= 10:
        ax.legend(fontsize=12, loc='best')
    
    # Labels
    ax.set_xlabel('frames_total', fontsize=14)
    ax.set_ylabel('mean_reward_10', fontsize=14)
    ax.grid(True, alpha=0.3)
    _decorate_plot(ax, comment, horizontal_grid)
    
    return ax


def load_monitor_losses(losses_dir):
    """Load monitored loss CSVs (losses_rank*.csv) into a dict {rank: DataFrame}."""
    import glob
    import re

    csv_paths = sorted(glob.glob(os.path.join(losses_dir, "losses_rank*.csv")))
    losses_by_rank = {}
    for path in csv_paths:
        match = re.search(r"losses_rank(\d+)\.csv$", os.path.basename(path))
        if match is None:
            continue
        rank = int(match.group(1))
        losses_by_rank[rank] = pd.read_csv(path)
    return losses_by_rank


def plot_monitor_losses(losses_dir, aggregate="mean", figsize=(15, 30), n_cols=1, scale=None, skip_losses=None, comment=None, horizontal_grid=False):
    """
    Plot monitor losses saved by train.py when args.monitor_losses=True.
    Expected files: losses_rank*.csv with columns:
    batch_num, policy_loss, value_loss, kld_loss, restoration_loss.
    """
    losses_by_rank = load_monitor_losses(losses_dir)
    if not losses_by_rank:
        raise FileNotFoundError(f"No losses_rank*.csv found in: {losses_dir}")

    # Infer loss columns from CSV header and skip the first index-like column.
    first_df = next(iter(losses_by_rank.values()))
    skip_set = set(skip_losses or [])
    loss_cols = [
        c for c in first_df.columns
        if c not in ("batch_num", "Unnamed: 0") and c not in skip_set
    ]
    if not loss_cols:
        raise ValueError("No loss columns found in monitor-loss CSV files.")

    n_rows = int(np.ceil(len(loss_cols) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize, sharex=True)
    axes = axes.flatten()

    if aggregate is None:
        for rank, df in sorted(losses_by_rank.items()):
            for ax, col in zip(axes, loss_cols):
                if col in df.columns:
                    ax.plot(df["batch_num"], df[col], alpha=0.8, label=f"rank {rank}")
        for ax in axes:
            ax.legend()
    else:
        agg = aggregate.lower()
        for ax, col in zip(axes, loss_cols):
            merged = None
            for rank, df in sorted(losses_by_rank.items()):
                if col not in df.columns:
                    continue
                tmp = df[["batch_num", col]].copy()
                tmp["batch_num"] = pd.to_numeric(tmp["batch_num"], errors="coerce")
                tmp[col] = pd.to_numeric(tmp[col], errors="coerce")
                tmp = tmp.dropna()
                # If duplicate batch_num exists inside one rank, average first.
                s = tmp.groupby("batch_num", as_index=True)[col].mean()
                s.name = f"rank_{rank}"
                if merged is None:
                    merged = s.to_frame()
                else:
                    # Use intersection so each aggregated point uses all ranks.
                    merged = merged.join(s, how="inner")
            if merged is None or merged.empty:
                continue
            merged = merged.sort_index()
            if agg == "median":
                y = merged.median(axis=1).values
                label = "median across ranks"
            else:
                y = merged.mean(axis=1).values
                label = "mean across ranks"
            x = merged.index.values
            ax.plot(x, y, label=label)
            ax.legend()

    for ax, col in zip(axes, loss_cols):
        ax.set_title(col)
        if scale:
            ax.set_yscale(scale)
        ax.grid(alpha=0.3)
    for ax in axes[len(loss_cols):]:
        ax.axis("off")
    axes[-1].set_xlabel("batch_num")
    axes[-2].set_xlabel("batch_num")
    fig.tight_layout()
    for ax in axes[:len(loss_cols)]:
        _decorate_plot(ax, None, horizontal_grid)
    _decorate_plot(axes[0], comment, False)
    return fig, axes


def load_monitor_cosines(cosines_dir):
    """Load cosine CSVs (cosine_const_rank*.csv) into dict {rank: DataFrame}."""
    import glob
    import re

    csv_paths = sorted(glob.glob(os.path.join(cosines_dir, "cosine_const_rank*.csv")))
    cosines_by_rank = {}
    for path in csv_paths:
        match = re.search(r"cosine_const_rank(\d+)\.csv$", os.path.basename(path))
        if match is None:
            continue
        rank = int(match.group(1))
        cosines_by_rank[rank] = pd.read_csv(path)
    return cosines_by_rank


def plot_monitor_cosines(
    cosines_dir,
    aggregate="mean",
    figsize=(12, 4),
    scale=None,
    last_batch_only=False,
    ranks_to_plot=None,
    comment=None,
    horizontal_grid=False,
):
    """
    Plot cosine_const logs saved by train.py when monitor_cosine_const=True.
    Expected columns: batch_num, step_idx, cosine_const.
    If last_batch_only=True, keep only the maximum batch_num before plotting.
    If ranks_to_plot is set, plot only that rank id.
    """
    cosines_by_rank = load_monitor_cosines(cosines_dir)
    if not cosines_by_rank:
        raise FileNotFoundError(f"No cosine_const_rank*.csv found in: {cosines_dir}")
    if ranks_to_plot is not None:
        rank_id = int(ranks_to_plot)
        try:
            rank_items = [(rank_id, cosines_by_rank[rank_id])]
        except KeyError:
            available_ranks = [rank for rank, _ in sorted(cosines_by_rank.items())]
            raise ValueError(
                f"Rank {rank_id} not found. Available ranks: {available_ranks}"
            )
    else:
        rank_items = sorted(cosines_by_rank.items())

    fig, ax = plt.subplots(1, 1, figsize=figsize)

    if aggregate is None:
        for rank, df in rank_items:
            tmp = df[["batch_num", "step_idx", "cosine_const"]].copy()
            tmp["batch_num"] = pd.to_numeric(tmp["batch_num"], errors="coerce")
            tmp["step_idx"] = pd.to_numeric(tmp["step_idx"], errors="coerce")
            tmp["cosine_const"] = pd.to_numeric(tmp["cosine_const"], errors="coerce")
            tmp = tmp.dropna().reset_index(drop=True)
            if last_batch_only:
                if tmp.empty:
                    continue
                tmp = tmp[tmp["batch_num"] == tmp["batch_num"].max()].reset_index(drop=True)
            x = np.arange(len(tmp))
            ax.plot(x, tmp["cosine_const"].values, alpha=0.8, label=f"rank {rank}")
        ax.legend()
    else:
        agg = aggregate.lower()
        merged = None
        for rank, df in rank_items:
            tmp = df[["batch_num", "step_idx", "cosine_const"]].copy()
            tmp["batch_num"] = pd.to_numeric(tmp["batch_num"], errors="coerce")
            tmp["step_idx"] = pd.to_numeric(tmp["step_idx"], errors="coerce")
            tmp["cosine_const"] = pd.to_numeric(tmp["cosine_const"], errors="coerce")
            tmp = tmp.dropna()
            if last_batch_only:
                if tmp.empty:
                    continue
                tmp = tmp[tmp["batch_num"] == tmp["batch_num"].max()]
            s = tmp.groupby(["batch_num", "step_idx"], as_index=True)["cosine_const"].mean()
            s.name = f"rank_{rank}"
            if merged is None:
                merged = s.to_frame()
            else:
                merged = merged.join(s, how="inner")
        if merged is None or merged.empty:
            raise ValueError("No overlapping (batch_num, step_idx) points across ranks.")
        merged = merged.sort_index()
        if agg == "median":
            y = merged.median(axis=1).values
            label = "median across ranks"
        else:
            y = merged.mean(axis=1).values
            label = "mean across ranks"
        x = np.arange(len(y))
        ax.plot(x, y, label=label)
        ax.legend()

    ax.set_title("cosine_const")
    if scale:
        ax.set_yscale(scale)
    ax.set_xlabel("step_in_plot" if last_batch_only else "global_step")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    _decorate_plot(ax, comment, horizontal_grid)
    return fig, ax
