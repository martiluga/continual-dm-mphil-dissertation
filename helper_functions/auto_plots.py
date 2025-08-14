# importing necessary packages
import matplotlib as mpl
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from .utils import make_folder, make_folder_unique, make_folder_existing
from .data_parser import get_2d_coords, get_clean_df, get_angles
import matplotlib.gridspec as gridspec
import argparse
from matplotlib.animation import FuncAnimation
from matplotlib.colors import Normalize
from mpl_toolkits.axes_grid1 import make_axes_locatable
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from scipy.stats import mode
from matplotlib.ticker import MaxNLocator, FixedLocator, FuncFormatter

# defining functions
def use_latex():
    # use latex rendering for plots
    mpl.rcParams.update({
        'text.usetex': False,
        'font.family': 'serif'
    })

# set font sizes for all plots
def set_font_sizes(large_font, medium_font, small_font):
    """Set global font sizes for all plots"""
    plt.rc('font', size=medium_font)          # controls default text sizes
    plt.rc('axes', titlesize=medium_font)     # fontsize of the axes title
    plt.rc('axes', labelsize=medium_font)    # fontsize of the x and y labels
    plt.rc('xtick', labelsize=small_font)    # fontsize of the tick labels
    plt.rc('ytick', labelsize=small_font)    # fontsize of the tick labels
    plt.rc('legend', fontsize=small_font)    # legend fontsize
    plt.rc('figure', titlesize=large_font)   # fontsize of the figure title

# function to make axes bold
def make_axes_bold():
    plt.rc('axes', labelweight='bold')
    plt.rc('axes', titleweight='bold')

# function that adds grid to plots
def add_grid():
    plt.rc('axes', grid=True)

# function to set dpi for all plots
def set_dpi(dpi):
    """Set global DPI for all plots"""
    plt.rcParams['figure.dpi'] = dpi

# TODO: Fill this out to plot basic data structures
def plot_basic(df, use_latex = True):
    return False

# function that terminates and saves plot if filepath is given
def terminate_plt(folder_path, plot_type:str):
    plt.tight_layout()
    if folder_path:
        plt.savefig(folder_path+"/"+plot_type+".pdf", bbox_inches='tight')
    plt.close()

# get the number of subplots for a list
def num_subplots(timesteps: list):
    if len(timesteps) == 1:
        return 1
    else:
        return len(timesteps)

# function that returns the settings for plotting
def plotting_settings():
    mpl.rcParams.update({'text.usetex': False, 'font.family': 'serif'})
    return plt.cm.viridis

# this function takes two dataframes and plots accuracy and context id
# TODO: use the retrieval of segments from custom metrics to avoid repetition
def plot_ctxs_acc(ctxs_df, accs_df, folder_path=None, cmap=plt.cm.viridis, timestep=None, add_title=False
                  , scatter_plot=True, every_x_ticks=200, add_cap=False):
    use_latex()
    ctxs = ctxs_df.to_numpy().flatten()
    accs = accs_df.to_numpy().flatten()
    unique_ctxs = np.unique(ctxs)
    color_dict = dict(zip(unique_ctxs, cmap(np.linspace(0, 1, len(unique_ctxs)))))

    fig, ax = plt.subplots(figsize=(10, 4))
    
    if scatter_plot:
        # Create scatter plot with colors based on context
        colors = [color_dict[ctx] for ctx in ctxs]
        ax.scatter(range(len(ctxs)), accs, c=colors, s=20)
    else:
        # Create line plot with colors based on context
        start = 0
        for i in range(1, len(ctxs)):
            if ctxs[i] != ctxs[i-1]:
                ax.plot(range(start, i+1), accs[start:i+1], color=color_dict[ctxs[i-1]])
                start = i
        ax.plot(range(start, len(ctxs)), accs[start:], color=color_dict[ctxs[-1]])

    if timestep is not None:
        ax.axvline(x=timestep, color='red', linestyle='--')

    ax.set_ylim([0.4,1])
    ax.set_xlabel("Trial Index (t)")
    ax.set_ylabel("Accuracy") 

    # add gray lines and ticks at y=0.5 and y=0.75 if add_cap
    ax.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5)
    if add_cap:
        ax.axhline(y=0.75, color='gray', linestyle='--', alpha=0.5)
        ax.set_yticks([0.40, 0.50, 0.75, 1.00])
    else:
        ax.set_yticks(list(ax.get_yticks()) + [0.5])
        
    # Find all context shift points
    context_shifts = [i-1 for i in range(1, len(ctxs)) if ctxs[i] != ctxs[i-1]]
    
    # Add vertical lines and ticks at context shifts
    if len(context_shifts) < 20:
        for i in context_shifts:
            ax.axvline(x=i, color='gray', linestyle='--', alpha=0.5)
        # Get current ticks and add context shift ticks
        all_ticks = sorted(list(set(context_shifts)))
    else:
        all_ticks=list(range(0, len(ctxs), 200))
    
    # add xtick at 0 and at the last timestep
    all_ticks.append(0)
    all_ticks.append(len(ctxs-1))
    ax.set_xticks(all_ticks)
    ax.set_xlim(0, len(ctxs)-1)

    if add_title:
        title = "Accuracy Colored by Context"
        ax.set_title(title)

    if folder_path:
        terminate_plt(folder_path, "plot_ctxs_accs")
    else:
        plt.show()

# plot histograms with angles
def plot_histogram_angles(movement_df, timesteps, name, folder_path=None, batch_size=256, cmap=plt.cm.viridis, vertical=True):
    use_latex()
    x, y = get_2d_coords(movement_df, batch_size)
    all_counts, hists = [], []

    for t in timesteps:
        angle_deg = (np.arctan2(y[t], x[t]) * 180 / np.pi + 360) % 360
        counts, bins = np.histogram(angle_deg, bins=30, range=(0,360))
        all_counts.append(counts)
        hists.append((counts, bins))

    vmax = np.max([c.max() for c in all_counts])
    n = len(timesteps)
    fig_size = (6, 4 * n) if vertical else (5 * n, 4)
    fig, axs = plt.subplots(n, 1 if vertical else n, figsize=fig_size, sharex=not vertical, sharey=vertical)
    axs = axs if isinstance(axs, np.ndarray) else [axs]

    for ax, (counts, bins), t in zip(axs, hists, timesteps):
        for i in range(len(counts)):
            ax.bar(bins[i], counts[i], width=bins[1]-bins[0], color=cmap(counts[i]/vmax), align='edge', edgecolor='black')
        ax.set_title(f"Timestep {t}")
        ax.set_xlim(0, 360)
        if vertical:
            ax.set_ylabel("Count")

    if vertical:
        axs[-1].set_xlabel("Angle (°)")
    else:
        axs[0].set_ylabel("Count")
        fig.supxlabel("Angle (°)", y=0.05)

    if folder_path:
        terminate_plt(folder_path, "histogram_angles_"+name)
    else:
        plt.show()

# plot classification accuracy vs boundary angle
def plot_classification_angle_histogram(df_acts, df_outboundaries, df_inboundaries, df_ctxs, folder_path=None, 
                                batch_size=256, hidden_dim=64, cmap=plt.cm.viridis, add_title=False):
    use_latex()
    arr_acts = df_acts.to_numpy().reshape(-1, batch_size, hidden_dim)
    total_timesteps = arr_acts.shape[0]
    acts_all = arr_acts
    input_boundaries = df_outboundaries.values.reshape(total_timesteps, batch_size, 2)
    output_boundaries = df_inboundaries.values.reshape(total_timesteps, batch_size, 2)
    contexts_all = df_ctxs.values.reshape(total_timesteps, batch_size)

    angles = []
    accuracies = []
    all_y_true = []
    all_y_pred = []

    for b in range(batch_size):
        X_b = acts_all[:, b, :]
        y_raw = contexts_all[:, b]
        y_b = (y_raw == 0).astype(int)

        ctx0_mask = (y_raw == 0)
        ctx1_mask = (y_raw == 1)
        ctx0_boundary = output_boundaries[ctx0_mask, b, :][0]
        ctx1_boundary = output_boundaries[ctx1_mask, b, :][0]

        dot_product = np.abs(np.dot(ctx0_boundary, ctx1_boundary))
        norms = np.linalg.norm(ctx0_boundary) * np.linalg.norm(ctx1_boundary)
        angle = np.degrees(np.arccos(np.clip(dot_product / norms, 0.0, 1.0)))

        X_train, X_test, y_train, y_test = train_test_split(
            X_b, y_b, test_size=0.2, random_state=42, stratify=y_b
        )

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        clf = LogisticRegression(penalty='l2', C=1.0, solver='lbfgs', random_state=42, max_iter=1000)
        clf.fit(X_train_scaled, y_train)
        y_pred = clf.predict(X_test_scaled)

        angles.append(angle)
        accuracies.append(accuracy_score(y_test, y_pred))
        all_y_true.extend(y_test)
        all_y_pred.extend(y_pred)

    bins = np.arange(0, 91, 10)
    bin_centers = (bins[:-1] + bins[1:]) / 2

    mean_accuracies = []
    std_accuracies = []
    for i in range(len(bins)-1):
        mask = (np.array(angles) >= bins[i]) & (np.array(angles) < bins[i+1])
        if np.sum(mask) > 0:
            mean_accuracies.append(np.mean(np.array(accuracies)[mask]))
            std_accuracies.append(np.std(np.array(accuracies)[mask]))
        else:
            mean_accuracies.append(np.nan)
            std_accuracies.append(np.nan)

    fig, ax = plt.subplots(figsize=(8, 4))
    
    # Normalize mean accuracies for color mapping
    norm = plt.Normalize(np.nanmin(mean_accuracies), np.nanmax(mean_accuracies))
    
    bars = ax.bar(bin_centers, mean_accuracies, width=8, alpha=0.7,
                 yerr=std_accuracies, capsize=5)
    
    # Color each bar according to its height using viridis colormap
    for bar, height in zip(bars, mean_accuracies):
        if not np.isnan(height):
            bar.set_color(cmap(norm(height)))
            bar.set_edgecolor('black')
    
    ax.set_xlabel(r'$\cos^{-1}(|CS|)$ (°)')
    ax.set_ylabel('Accuracy')
    if add_title:
        ax.set_title('Average Classification Accuracy vs Boundary Angle')
    ax.grid(True)
    
    plt.tight_layout()

    if folder_path:
        terminate_plt(folder_path, "classification_accuracy_histogram")
    else:
        plt.show()

    print(f"\nOverall statistics:")
    print(f"Average accuracy: {np.mean(accuracies):.3f} ± {np.std(accuracies):.3f}")
    print(f"Average angle: {np.mean(angles):.1f} ± {np.std(angles):.1f} degrees")
    print(f"\nMean Classification Report Across All Batches:")
    print(classification_report(all_y_true, all_y_pred, target_names=['Context 0', 'Context 1']))


# this gives out a 3d histogram with angles
def plot_3d_histogram_angles(movement_df, name, folder_path=None, batch_size=256, bin_size=10, cmap=plt.cm.viridis):
    use_latex()
    x, y = get_2d_coords(movement_df, batch_size)
    bins = int(360 / bin_size)
    edges = np.linspace(0, 2*np.pi, bins+1, endpoint=False)
    centers = np.degrees((edges[:-1] + edges[1:]) / 2)
    hist = np.array([np.histogram((np.arctan2(y[t], x[t]) + 2*np.pi) % (2*np.pi), bins=edges)[0] for t in range(len(x))])
    xpos, ypos = np.meshgrid(centers, np.arange(len(x)))
    xpos, ypos, dz = xpos.ravel(), ypos.ravel(), hist.ravel()

    fig = plt.figure(figsize=(14, 7))
    ax = fig.add_subplot(111, projection='3d')
    norm = plt.Normalize(dz.min(), dz.max())
    ax.bar3d(xpos, ypos, 0, bin_size, 1, dz, color=cmap(norm(dz)), shade=True)
    ax.set_xlabel('Angle (°)', labelpad=20)
    ax.set_ylabel('Timestep (t)', labelpad=10)
    ax.set_zlabel('Count', labelpad=10)
    ax.set_xticks(np.arange(0, 360, 45))
    ax.set_xticklabels([f'{d}°' for d in np.arange(0, 360, 45)], rotation=45, ha='right')

    fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, shrink=0.6, pad=0.05, label='Vector count')

    if folder_path:
        terminate_plt(folder_path, "3d_histogram_angles_"+name)
    else:
        plt.show()

# plot polar histogram
def plot_polar_2dhistogram(movement_df, timesteps, name, folder_path=None, cmap=plt.cm.viridis):
    use_latex()
    x, y = get_2d_coords(movement_df)
    angles = [(np.arctan2(y[t], x[t]) + 2*np.pi) % (2*np.pi) for t in timesteps]
    hists = [np.histogram(a, bins=36, range=(0, 2*np.pi))[0] for a in angles]
    vmax = np.max([h.max() for h in hists])

    fig = plt.figure(figsize=(6*len(timesteps), 5))
    gs = gridspec.GridSpec(1, len(timesteps) + 1, width_ratios=[1]*len(timesteps) + [0.05], wspace=0.3)
    axs = [fig.add_subplot(gs[0, i], projection='polar') for i in range(len(timesteps))]

    for ax, hist, t in zip(axs, hists, timesteps):
        ax.bar(np.linspace(0, 2*np.pi, 36, endpoint=False), hist, width=2*np.pi/36,
               color=cmap(hist/vmax), edgecolor='black')
        ax.set_ylim(0, vmax)
        ax.set_title(f"Timestep {t}")
        ax.set_theta_zero_location("N")
        ax.set_theta_direction(-1)

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, vmax))
    sm.set_array([])
    cbar_ax = fig.add_subplot(gs[0, -1])
    fig.colorbar(sm, cax=cbar_ax, label='Vector Count')

    if folder_path:
        terminate_plt(folder_path, "polar_2d_histogram_"+name)
    else:
        plt.show()

# plot animation of polar 2d histogram
def animate_polar_histogram(df, name, max_frames=100, bins=36, cmap=plt.cm.viridis,
                            interval=100, folder_path=None, fps=10, dpi=150, batch_size=256):
    x, y = get_2d_coords(df, batch_size)
    t_max, B = x.shape
    skip = max(1, t_max // max_frames)
    t_frames = np.arange(0, t_max, skip)
    fig = plt.figure(figsize=(6, 6))
    ax = fig.add_subplot(111, projection='polar')
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    angles0 = (np.arctan2(y[0], x[0]) + 2*np.pi) % (2*np.pi)
    hist0, bin_edges = np.histogram(angles0, bins=bins, range=(0, 2*np.pi))
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    width = 2*np.pi / bins

    bars = ax.bar(bin_centers, hist0, width=width,
                  color=cmap(hist0 / hist0.max()), edgecolor='black')
    ax.set_ylim(0, hist0.max())
    title = ax.set_title(f"Timestep 0")

    def update(frame_idx):
        t = t_frames[frame_idx]
        angles = (np.arctan2(y[t], x[t]) + 2*np.pi) % (2*np.pi)
        hist, _ = np.histogram(angles, bins=bins, range=(0, 2*np.pi))

        vmax = max(bar.get_height() for bar in bars)
        new_vmax = max(vmax, hist.max())
        ax.set_ylim(0, new_vmax)

        # update each bar
        for bar, h in zip(bars, hist):
            bar.set_height(h)
            bar.set_color(cmap(h / new_vmax) if new_vmax > 0 else cmap(0))

        title.set_text(f"Timestep {t}")
        return (*bars, title)

    anim = FuncAnimation(fig, update, frames=len(t_frames),
                         blit=True, interval=interval)
    if folder_path:
        anim.save(folder_path+"/2d_hist_animation_"+name+".gif", fps=fps, dpi=dpi)
    return anim

# plot polar histogram
def plot_polar_2d_boundaries(movement_df, stimuli_df, in_boundaries_df, out_boundaries_df, name,
                            timesteps, select_batch=0,
                            folder_path=None, batch_size=256, cmap=plt.cm.viridis):
    use_latex()
    mov_x, mov_y     = get_2d_coords(movement_df,      batch_size)
    stim_x, stim_y   = get_2d_coords(stimuli_df,       batch_size)
    in_x, in_y       = get_2d_coords(in_boundaries_df, batch_size, select_batch)
    out_x, out_y     = get_2d_coords(out_boundaries_df,batch_size, select_batch)
    theta            = np.linspace(0, 2*np.pi, 360, endpoint=False)

    # determine global maxima for histogram normalization
    stim_max = 0
    mov_max  = 0
    for t in timesteps:
        angles_s = (np.arctan2(stim_y[t], stim_x[t]) + 2*np.pi) % (2*np.pi)
        counts_s, _ = np.histogram(angles_s, bins=36, range=(0, 2*np.pi))
        stim_max = max(stim_max, counts_s.max() if counts_s.size else 0)
        angles_m = (np.arctan2(mov_y[t], mov_x[t]) + 2*np.pi) % (2*np.pi)
        counts_m, _ = np.histogram(angles_m, bins=36, range=(0, 2*np.pi))
        mov_max = max(mov_max, counts_m.max() if counts_m.size else 0)

    n = len(timesteps)
    fig = plt.figure(figsize=(6 * n, 16))
    gs  = gridspec.GridSpec(4, n, hspace=0.6)
    fig.suptitle(f"Polar Histograms for Batch {select_batch}", fontsize=16, y=1.05)

    for i, t in enumerate(timesteps):
        # Input region shading
        in_bx, in_by = in_x[t], in_y[t]
        in_dot = in_bx * np.cos(theta) + in_by * np.sin(theta)
        in_pos = in_dot >= 0
        ax0 = fig.add_subplot(gs[0, i], projection='polar')
        ax0.fill_between(theta, 0, 1, where=in_pos, color='lightyellow', alpha=0.5)
        ax0.fill_between(theta, 0, 1, where=~in_pos, color='plum', alpha=0.5)
        ax0.set_title(f"Input Region\nT={t}", va='bottom')
        ax0.set_yticklabels([])
        ax0.set_ylim(0, 1.2)
        ax0.set_theta_zero_location("N"); ax0.set_theta_direction(-1)

        # Stimulus histogram (normalized across timesteps)
        stim_angles = (np.arctan2(stim_y[t], stim_x[t]) + 2*np.pi) % (2*np.pi)
        stim_counts, stim_bins = np.histogram(stim_angles, bins=36, range=(0, 2*np.pi))
        stim_centers = (stim_bins[:-1] + stim_bins[1:]) / 2
        stim_region = (in_bx * np.cos(stim_centers) + in_by * np.sin(stim_centers)) >= 0
        ax1 = fig.add_subplot(gs[1, i], projection='polar')
        ax1.bar(
            stim_centers,
            stim_counts,
            width=2*np.pi/36,
            color=[('lightyellow' if r else 'plum') for r in stim_region],
            edgecolor='black'
        )
        ax1.set_title("Stimulus Histogram")
        ax1.set_yticklabels([])
        ax1.set_ylim(0, stim_max * 1.1)
        ax1.set_theta_zero_location("N"); ax1.set_theta_direction(-1)

        # Output region shading
        out_bx, out_by = out_x[t], out_y[t]
        out_dot = out_bx * np.cos(theta) + out_by * np.sin(theta)
        out_pos = out_dot >= 0
        ax2 = fig.add_subplot(gs[2, i], projection='polar')
        ax2.fill_between(theta, 0, 1, where=out_pos, color='lightyellow', alpha=0.5)
        ax2.fill_between(theta, 0, 1, where=~out_pos, color='plum', alpha=0.5)
        ax2.set_title("Output Region")
        ax2.set_yticklabels([])
        ax2.set_ylim(0, 1.2)
        ax2.set_theta_zero_location("N"); ax2.set_theta_direction(-1)

        # Movement histogram (normalized across timesteps)
        mov_angles = (np.arctan2(mov_y[t], mov_x[t]) + 2*np.pi) % (2*np.pi)
        mov_counts, mov_bins = np.histogram(mov_angles, bins=36, range=(0, 2*np.pi))
        mov_centers = (mov_bins[:-1] + mov_bins[1:]) / 2
        mov_region = (out_bx * np.cos(mov_centers) + out_by * np.sin(mov_centers)) >= 0
        ax3 = fig.add_subplot(gs[3, i], projection='polar')
        ax3.bar(
            mov_centers,
            mov_counts,
            width=2*np.pi/36,
            color=[('lightyellow' if r else 'plum') for r in mov_region],
            edgecolor='black'
        )
        ax3.set_title("Movement Histogram")
        ax3.set_yticklabels([])
        ax3.set_ylim(0, mov_max * 1.1)
        ax3.set_theta_zero_location("N"); ax3.set_theta_direction(-1)

    if folder_path:
        terminate_plt(folder_path, "plot_polar_2d_boundaries_"+name+"_batch_index_"+str(select_batch))
    else:
        plt.show()

# plot polar histograms of 2d boundaries
def plot_polar_2d_boundaries_vother(movement_df, stimuli_df, in_boundaries_df, out_boundaries_df,
                            timesteps, folder_path=None, batch_size=256, cmap=plt.cm.viridis):
    
    use_latex()
    mov_x, mov_y     = get_2d_coords(movement_df,      batch_size)
    stim_x, stim_y   = get_2d_coords(stimuli_df,       batch_size)
    in_x, in_y       = get_2d_coords(in_boundaries_df, batch_size)
    out_x, out_y     = get_2d_coords(out_boundaries_df,batch_size)
    theta            = np.linspace(0, 2*np.pi, 360, endpoint=False)
    n = len(timesteps)
    fig = plt.figure(figsize=(6 * n, 8))
    gs  = gridspec.GridSpec(2, n, hspace=0.6)

    for i, t in enumerate(timesteps):
        in_bx, in_by   = in_x[t, 0],   in_y[t, 0]
        out_bx, out_by = out_x[t, 0],  out_y[t, 0]

        # Stimulus histogram + input region
        stim_angles = (np.arctan2(stim_y[t], stim_x[t]) + 2*np.pi) % (2*np.pi)
        stim_counts, stim_bins = np.histogram(stim_angles, bins=36, range=(0, 2*np.pi))
        stim_centers = (stim_bins[:-1] + stim_bins[1:]) / 2
        stim_region = (in_bx*np.cos(stim_centers) + in_by*np.sin(stim_centers)) >= 0

        ax0 = fig.add_subplot(gs[0, i], projection='polar')
        # background shading
        ax0.fill_between(theta, 0, 1,
                         where=(in_bx*np.cos(theta)+in_by*np.sin(theta))>=0,
                         color='lightyellow', alpha=0.3)
        ax0.fill_between(theta, 0, 1,
                         where=(in_bx*np.cos(theta)+in_by*np.sin(theta))<0,
                         color='plum', alpha=0.3)
        # histogram bars
        ax0.bar(stim_centers,
                stim_counts,
                width=2*np.pi/36,
                color=[ 'lightyellow' if r else 'plum' for r in stim_region ],
                edgecolor='black')
        ax0.set_title(f"Stimulus on Input Region\nT={t}", va='bottom')
        ax0.set_yticklabels([]); ax0.set_ylim(0, max(stim_counts)*1.1)
        ax0.set_theta_zero_location("N"); ax0.set_theta_direction(-1)

        # Movement histogram + output region
        mov_angles = (np.arctan2(mov_y[t], mov_x[t]) + 2*np.pi) % (2*np.pi)
        mov_counts, mov_bins = np.histogram(mov_angles, bins=36, range=(0, 2*np.pi))
        mov_centers = (mov_bins[:-1] + mov_bins[1:]) / 2
        mov_region = (out_bx*np.cos(mov_centers) + out_by*np.sin(mov_centers)) >= 0

        ax1 = fig.add_subplot(gs[1, i], projection='polar')
        # background shading
        ax1.fill_between(theta, 0, 1,
                         where=(out_bx*np.cos(theta)+out_by*np.sin(theta))>=0,
                         color='lightyellow', alpha=0.3)
        ax1.fill_between(theta, 0, 1,
                         where=(out_bx*np.cos(theta)+out_by*np.sin(theta))<0,
                         color='plum', alpha=0.3)
        # histogram bars
        ax1.bar(mov_centers,
                mov_counts,
                width=2*np.pi/36,
                color=[ 'lightyellow' if r else 'plum' for r in mov_region ],
                edgecolor='black')
        ax1.set_title("Movements on Output Region")
        ax1.set_yticklabels([]); ax1.set_ylim(0, max(mov_counts)*1.1)
        ax1.set_theta_zero_location("N"); ax1.set_theta_direction(-1)

    if folder_path:
        terminate_plt(folder_path, "plot_polar_2d_boundaries_v2")
    else:
        plt.show()

# plot value statistics over time
def plot_vs(vs_df, df_ctxs, folder_path=None, cmap=plt.cm.viridis, add_title=False, add_std=True, show_legend=False, cmap_tone=0.5, every_x_ticks=100):
    use_latex()
    vs = vs_df.to_numpy()
    
    # --- layout: main axis + small strip below, shared x
    fig = plt.figure(figsize=(10, 4))
    gs = fig.add_gridspec(nrows=2, ncols=1, height_ratios=[6, 0.9], hspace=0)
    
    ax = fig.add_subplot(gs[0, 0])
    cax = fig.add_subplot(gs[1, 0], sharex=ax)
    
    # Make sure x-label from cax doesn't push things apart
    ax.tick_params(axis='x', which='both', labelbottom=False)
    
    # --- main plot
    mean = np.mean(vs, axis=1)
    std = np.std(vs, axis=1)
    
    ax.plot(mean, color=cmap(cmap_tone), label='Mean Value')
    if add_std:
        ax.fill_between(np.arange(len(mean)),
                      mean - std,
                      mean + std,
                      alpha=0.3, color=cmap(cmap_tone), label='\u00b11 Standard Deviation')
        ymin, ymax = (mean - std).min(), (mean + std).max()
    else:
        ymin, ymax = mean.min(), mean.max()

    # labels/title
    ax.set_ylabel('$\\hat{r}_t$')
    if add_title:
        ax.set_title('Value Statistics Over Time')

    # limits
    pad = max((ymax - ymin) * 0.05, 1e-6)
    ax.set_ylim(ymin - pad, ymax + pad)
    ax.set_xlim(0, len(vs)-1)

    # legend outside (optional)
    if show_legend:
        leg = ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1.0), borderaxespad=0.0)
        fig.subplots_adjust(right=0.82)

    # --- context strip below (single place for x-ticks/label)
    if isinstance(df_ctxs, pd.DataFrame):
        contexts = df_ctxs.iloc[:,0].values
    else:
        contexts = np.array(df_ctxs)
        
    cax.imshow(contexts.reshape(1, -1),
               aspect='auto',
               cmap='viridis',
               interpolation='nearest',
               extent=[-0.5, len(vs) - 0.5, 0, 1],
               origin='upper')
    plt.subplots_adjust(hspace=0)
    
    cax.set_yticks([])
    cax.set_xlabel('Trial Index (t)')

    # context change lines on both axes
    change_idxs = np.where(contexts[1:] != contexts[:-1])[0]
    max_ctx = max(1, contexts.max())
    if len(change_idxs) < 20:
        for x in change_idxs:
            color = plt.cm.viridis(contexts[x] / max_ctx)
            ax.axvline(x=x, color='gray', linestyle='--', linewidth=2.0)
            cax.axvline(x=x, color='gray', linestyle='--', linewidth=2.0)

    if len(change_idxs) < 20:
        xticks = np.unique(np.r_[0, change_idxs, len(vs)-1])
    else:
        xticks = list(range(0, len(vs), every_x_ticks))

    cax.set_xticks(xticks)
    cax.set_xticklabels(xticks)

    # done
    if folder_path:
        terminate_plt(folder_path, "plot_vs_stats")
    else:
        plt.show()

# plot reward prediction error and change frequency analysis
def plot_rpe(df_diff_rew, df_ctxs, window_size, folder_path=None, cmap=plt.cm.viridis, 
             add_title=False, add_std=True, show_legend=True, cmap_tone=0.5, add_stabilization_line=False):
    """Plot reward prediction error and change frequency analysis"""
    use_latex()

    # Calculate mean and std across batches
    mean_signal = df_diff_rew.mean(axis=1)
    std_signal = df_diff_rew.std(axis=1)

    # Create figure with main plot and context strip
    fig = plt.figure(figsize=(12, 4))
    gs = fig.add_gridspec(nrows=2, ncols=1, height_ratios=[6, 0.9], hspace=0)
    
    ax = fig.add_subplot(gs[0, 0])
    cax = fig.add_subplot(gs[1, 0], sharex=ax)
    
    # Make sure x-label from cax doesn't push things apart
    ax.tick_params(axis='x', which='both', labelbottom=False)

    # Plot mean with error bands if requested
    if add_std:
        ax.fill_between(range(len(mean_signal)),
                       mean_signal - std_signal,
                       mean_signal + std_signal,
                       alpha=0.3, color=cmap(cmap_tone),
                       label='\u00b11 SD')

    # Plot mean line
    ax.plot(mean_signal, color=cmap(cmap_tone),
            label='Mean RPE', linewidth=2)

    # Plot example batch RPE in stronger color
    example_batch = 0
    ax.plot(df_diff_rew.iloc[:, example_batch],
            color=cmap(0.3), alpha=0.7,
            label=f'Batch 0', linewidth=1)

    # Labels and title
    ax.set_ylabel('$\delta_t$')
    if add_title:
        ax.set_title('Reward Prediction Error Analysis')

    # Legend
    if show_legend:
        leg = ax.legend(loc='upper left', bbox_to_anchor=(1.01, 1.0),
                       borderaxespad=0.0, fontsize='small')
        fig.subplots_adjust(right=0.92)

    # Grid
    ax.grid(True, alpha=0.3)

    # Context strip
    contexts = df_ctxs.iloc[:,0].values
    cax.imshow(contexts.reshape(1, -1),
               aspect='auto',
               cmap='viridis',
               interpolation='nearest',
               extent=[-0.5, len(df_diff_rew) - 0.5, 0, 1],
               origin='upper')
    
    cax.set_yticks([])
    cax.set_xlabel('Trial Index (t)')

    # Context change lines on both axes
    change_idxs = np.where(contexts[1:] != contexts[:-1])[0]
    max_ctx = max(1, contexts.max())
    if len(change_idxs) < 20:
        for x in change_idxs:
            color = plt.cm.viridis(contexts[x] / max_ctx)
            ax.axvline(x=x, color='gray', linestyle='--', linewidth=2.0)
            cax.axvline(x=x, color='gray', linestyle='--', linewidth=2.0)

    if len(change_idxs) < 20:
        xticks = np.unique(np.r_[0, change_idxs, len(df_diff_rew)-1])
    else:
        xticks = list(range(0, len(df_diff_rew), 200))

    cax.set_xticks(xticks)
    cax.set_xticklabels(xticks)

    # Save or show
    if folder_path:
        terminate_plt(folder_path, "reward_prediction_error")
    else:
        plt.show()

# plot weight norms over time
def plot_weight_norms(df_output_weights, df_ctxs, folder_path=None, hidden_dim=64, cmap=plt.cm.viridis,
                     select_batch=None, batch_size=256, out_dim=2, add_title=False, add_std=True,
                     show_legend=False, every_x_ticks=200, cmap_tone=0.5, single_batch=False):
    use_latex()

    # case in which a single batch was saved
    if single_batch:
        weights = df_output_weights.values.reshape(-1, hidden_dim, out_dim)
    else:
        weights = df_output_weights.values.reshape(-1, batch_size, hidden_dim, out_dim)
    
    # --- layout: main axis + small strip below, shared x
    fig = plt.figure(figsize=(10, 4))
    gs = fig.add_gridspec(nrows=2, ncols=1, height_ratios=[6, 0.9], hspace=0)
    
    ax = fig.add_subplot(gs[0, 0])
    cax = fig.add_subplot(gs[1, 0], sharex=ax)
    
    # Make sure x-label from cax doesn't push things apart
    ax.tick_params(axis='x', which='both', labelbottom=False)
    
    colors = [cmap(0.3), cmap(0.7)]  # Two green-ish tones from viridis
    
    # --- main plot
    if select_batch is not None or single_batch:
        # Plot single batch
        if single_batch:
            weights_batch = weights
        else:
            weights_batch = weights[:, select_batch, :, :]
        weights_batch = weights_batch.reshape(-1, hidden_dim, 2)
        norms = np.linalg.norm(weights_batch, axis=1)  # Shape: (timesteps, 2)
        ax.plot(norms[:, 0], color=colors[0], label='X component')
        ax.plot(norms[:, 1], color=colors[1], label='Y component')
    else:
        # Plot mean and 1.96*SEM across all batches
        all_norms = []
        for b in range(batch_size):
            weights_batch = weights[:, b, :, :]
            weights_batch = weights_batch.reshape(-1, hidden_dim, 2)
            norms = np.linalg.norm(weights_batch, axis=1)
            all_norms.append(norms)
        all_norms = np.array(all_norms)
        
        norms_mean = np.mean(all_norms, axis=0)
        norms_sem = np.std(all_norms, axis=0) / np.sqrt(batch_size)
        ci95 = 1.96 * norms_sem
        
        for i, (mean, ci, color) in enumerate(zip(norms_mean.T, ci95.T, colors)):
            ax.plot(mean, color=color, label=f'{"X" if i==0 else "Y"} component')
            if add_std:
                ax.fill_between(np.arange(len(mean)),
                              mean - ci,
                              mean + ci,
                              alpha=0.3, color=color)

    # labels/title
    ax.set_ylabel('L2 Norm')
    if add_title:
        base = 'Output Weight Norms Over Time'
        if select_batch is not None:
            base += f' (Batch {select_batch})'
        ax.set_title(base)

    # legend outside (optional)
    if show_legend:
        leg = ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1.0), borderaxespad=0.0)
        fig.subplots_adjust(right=0.82)

    # --- context strip below
    contexts = df_ctxs.iloc[:,0].values
    cax.imshow(contexts.reshape(1, -1),
               aspect='auto',
               cmap='viridis',
               interpolation='nearest',
               extent=[-0.5, len(weights) - 0.5, 0, 1],
               origin='upper')
    plt.subplots_adjust(hspace=0)
    
    cax.set_yticks([])
    cax.set_xlabel('Trial Index (t)')

    # context change lines on both axes
    change_idxs = np.where(contexts[1:] != contexts[:-1])[0]
    max_ctx = max(1, contexts.max())
    if len(change_idxs) < 20:
        for x in change_idxs:
            color = plt.cm.viridis(contexts[x] / max_ctx)
            ax.axvline(x=x, color='gray', linestyle='--', linewidth=2.0)
            cax.axvline(x=x, color='gray', linestyle='--', linewidth=2.0)

    if len(change_idxs) < 20:
        xticks = np.unique(np.r_[0, change_idxs, len(weights)-1])
    else:
        xticks = list(range(0, len(weights), every_x_ticks))

    cax.set_xticks(xticks)
    cax.set_xticklabels(xticks)

    # done
    if folder_path:
        suffix = f"_batch_{select_batch}" if select_batch is not None else "_mean" if not single_batch else "_single_batch"
        terminate_plt(folder_path, "weight_norms" + suffix)
    else:
        plt.show()


# plot value distribution heatmap
def plot_vs_heatmap(vs_df, folder_path=None, cmap=plt.cm.viridis):
    use_latex()
    vs = vs_df.to_numpy()
    plt.figure(figsize=(12, 6))
    im = plt.imshow(vs.T, aspect='auto', cmap=cmap,
                  extent=[0, vs.shape[0], 0, vs.shape[1]])
    
    plt.colorbar(im).set_label('Expected Value')
    plt.xlabel('Timestep (t)')
    plt.ylabel('Batch Index') 
    plt.title('Value Distribution Across Time')
    
    if folder_path:
        terminate_plt(folder_path, "plot_vs_heatmap")
    else:
        plt.show()

# plot polar histogram of angular differences
def plot_polar_hist_angle_diff(df_stim, df_out, timesteps, folder_path=None, batch_size=256, cmap=plt.cm.viridis):
    use_latex()
    
    # Compute angles and their differences
    angle_stim = get_angles(df_stim, batch_size).reshape(-1, batch_size)
    angle_out = get_angles(df_out, batch_size).reshape(-1, batch_size)
    angle_diff = (angle_stim - angle_out)
    angle_diff_wrapped = (angle_diff + 2 * np.pi) % (2 * np.pi)  # Shift to [0, 2π]
    selected_diffs = angle_diff_wrapped[timesteps]
    hists = [np.histogram(diff, bins=36, range=(0, 2*np.pi))[0] for diff in selected_diffs]
    
    # Create figure and polar subplots
    fig = plt.figure(figsize=(6 * len(timesteps), 5))
    axs = [fig.add_subplot(1, len(timesteps), i+1, projection='polar') for i in range(len(timesteps))]

    # Plot each polar histogram with its own vmax
    for ax, hist, t in zip(axs, hists, timesteps):
        theta = np.linspace(0, 2 * np.pi, 36, endpoint=False)
        vmax = hist.max()
        colors = cmap(hist / vmax if vmax > 0 else 0)
        
        ax.bar(theta, hist, width=2 * np.pi / 36, color=colors, edgecolor='black')
        ax.set_ylim(0, vmax)
        ax.set_title(f"Timestep {t}, Angle stim - out")
        ax.set_theta_zero_location("N")
        ax.set_theta_direction(-1)

        # Add colorbar specific to each axis
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=Normalize(0, vmax))
        sm.set_array([])
        fig.colorbar(sm, ax=ax, orientation='vertical', shrink=0.8, label='Vector Count')

    if folder_path:
        terminate_plt(folder_path, "polar_hist_angle_diff_independent")
    else:
        plt.show()

# plot cosine similarity between two vectors
def plot_cosine_similarity(
    df_stim, df_out, df_ctxs, folder_path=None, name="stim_out_",
    batch_size=256, cmap=plt.cm.viridis, select_batch=None,
    select_timestep=None, add_title=False, add_std=True,
    show_legend=False, every_x_ticks=200, cmap_tone=0.5):
    use_latex()

    stim_array = df_stim.to_numpy().reshape(-1, batch_size, 2)
    out_array  = df_out.to_numpy().reshape(-1, batch_size, 2)

    if select_timestep is not None:
        if isinstance(select_timestep, list):
            select_timestep = select_timestep[0]
        fixed_stim = stim_array[select_timestep:select_timestep+1]
        u = fixed_stim / np.linalg.norm(fixed_stim, axis=2, keepdims=True)
        v = out_array  / np.linalg.norm(out_array,  axis=2, keepdims=True)
        cos_sim = np.abs(np.sum(u * v, axis=2))
    else:
        u = stim_array / np.linalg.norm(stim_array, axis=2, keepdims=True)
        v = out_array  / np.linalg.norm(out_array,  axis=2, keepdims=True)
        cos_sim = np.abs(np.sum(u * v, axis=2))

    T = cos_sim.shape[0]

    # --- layout: main axis + small strip below, shared x
    fig = plt.figure(figsize=(10, 4))  # remove constrained_layout
    gs  = fig.add_gridspec(nrows=2, ncols=1, height_ratios=[6, 0.9], hspace=0)  # force no vertical space

    ax  = fig.add_subplot(gs[0, 0])
    cax = fig.add_subplot(gs[1, 0], sharex=ax)

    # Make sure x-label from cax doesn't push things apart
    ax.tick_params(axis='x', which='both', labelbottom=False)

    # --- main plot
    if select_batch is not None:
        cos_sim_batch = cos_sim[:, select_batch]
        ax.plot(cos_sim_batch, color=cmap(cmap_tone), label=f'|CS|, Batch {select_batch}')
        ymin, ymax = cos_sim_batch.min(), cos_sim_batch.max()
    else:
        mean_cos = np.mean(cos_sim, axis=1)
        std_cos  = np.std(cos_sim, axis=1)
        ax.plot(mean_cos, color=cmap(cmap_tone), label='Mean |CS|')
        if add_std:
            ax.fill_between(np.arange(T), mean_cos - std_cos, mean_cos + std_cos,
                            alpha=0.3, color=cmap(cmap_tone), label='\u00b11 Standard Deviation')
            ymin, ymax = (mean_cos - std_cos).min(), (mean_cos + std_cos).max()
        else:
            ymin, ymax = mean_cos.min(), mean_cos.max()

    # 2D random alignment reference
    ax.axhline(y=0.637, color='gray', linestyle='--', alpha=0.5, label='2D Random Alignment', linewidth=2)
    
    # Set only min, max and 0.637 y-ticks
    ax.set_yticks([ymin, 0.637, 1.0])

    # labels/title
    ax.set_ylabel('|CS|')
    if add_title:
        base = {
            'stim_out_': 'Absolute Cosine Similarity Between Stimulus and Output Vectors',
            'outb_out_': 'Absolute Cosine Similarity Between Output Boundaries and Output Vectors',
            'inb_out_': 'Absolute Cosine Similarity Between Input Boundaries and Output Vectors'
        }.get(name, 'Absolute Cosine Similarity')
        if select_timestep is not None:
            base += f' (Fixed at t={select_timestep})'
        ax.set_title(base)

    # limits
    pad = max((ymax - ymin) * 0.05, 1e-6)
    ax.set_ylim(max(0, ymin - pad), min(1, ymax + pad))
    ax.set_xlim(0, T-1)

    # legend outside (optional)
    if show_legend:
        # put it just outside top-right of the main axes
        leg = ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1.0), borderaxespad=0.0)
        # give a bit more right margin so it never clips
        fig.subplots_adjust(right=0.82)

    # --- context strip below (single place for x-ticks/label)
    contexts = df_ctxs.iloc[:, 0].to_numpy()
    # draw as a 1xT image; extent aligns pixel centers with integer tick marks
    cax.imshow(contexts.reshape(1, -1),
               aspect='auto', 
               cmap='viridis',
               interpolation='nearest',
               extent=[-0.5, T - 0.5, 0, 1],
               # Position context strip exactly below plot
               origin='upper')
    # Remove spacing between plots
    plt.subplots_adjust(hspace=0)
    
    cax.set_yticks([])
    cax.set_xlabel('Trial Index (t)')

    # only show x ticks on the context strip
    ax.tick_params(axis='x', which='both', labelbottom=False)

    # context change lines on both axes
    change_idxs = np.where(contexts[1:] != contexts[:-1])[0]
    max_ctx = max(1, contexts.max())
    if len(change_idxs) < 20:
        for x in change_idxs:
            color = plt.cm.viridis(contexts[x] / max_ctx)
            ax.axvline(x=x, color='gray', linestyle='--', linewidth=2.0)
        cax.axvline(x=x, color='gray', linestyle='--', linewidth=2.0)

    if len(change_idxs) < 20:
        xticks = np.unique(np.r_[0, change_idxs, T-1])
    else:
        xticks = list(range(0, T, every_x_ticks))

    cax.set_xticks(xticks)
    cax.set_xticklabels(xticks)

    # done
    if folder_path:
        suffix = f"_batch_{select_batch}" if select_batch is not None else "_mean"
        if select_timestep is not None:
            suffix += f"_fixed_t{select_timestep}"
        terminate_plt(folder_path, "cosine_similarity_" + name + suffix)
    else:
        plt.show()

# plotting the absolute angular error
def plot_angular_error(df_stim, df_out, batch_size=256, folder_path=None, cmap=plt.cm.viridis):
    use_latex()
    stim_array = df_stim.to_numpy().reshape(-1, batch_size, 2)
    out_array = df_out.to_numpy().reshape(-1, batch_size, 2)
    angle_stim = np.arctan2(stim_array[:,:,1], stim_array[:,:,0])
    angle_out = np.arctan2(out_array[:,:,1], out_array[:,:,0])
    angle_diff = np.abs((angle_stim - angle_out + np.pi) % (2*np.pi) - np.pi)
    angle_diff_deg = np.degrees(angle_diff)
    mean_diff = np.mean(angle_diff_deg, axis=1)
    std_diff = np.std(angle_diff_deg, axis=1)

    plt.figure(figsize=(8, 5))
    plt.plot(mean_diff, color=cmap(0.7), label='Mean Angular Difference')
    plt.fill_between(np.arange(len(mean_diff)), mean_diff - std_diff, mean_diff + std_diff, color=cmap(0.4), alpha=0.3, label='\u00b11 Standard Deviation')
    plt.xlabel("Timestep")
    plt.ylabel("Angular Difference (degrees)")
    plt.title("Absolute Mean Angular Difference Over Time")
    plt.ylim(0, 180)
    plt.grid(True)
    plt.legend()
    if folder_path:
        terminate_plt(folder_path, "angular_error_")
    else:
        plt.show()

# vector field plot bt stimulus and output
def plot_vector_field(df_stim, df_out, timesteps=[0, 900], stride=10, batch_size=256, folder_path=None):
    use_latex()
    stim_array = df_stim.to_numpy().reshape(-1, batch_size, 2)
    out_array = df_out.to_numpy().reshape(-1, batch_size, 2)
    n_vectors = batch_size // stride
    x = np.zeros(n_vectors)
    y = np.zeros(n_vectors)
    n_plots = len(timesteps)
    n_cols = min(4, n_plots)
    n_rows = (n_plots + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(8*n_cols, 8*n_rows))
    axes = np.array(axes).flatten()
    colors = plt.cm.viridis(np.linspace(0.3, 0.8, 2))

    for i, timestep in enumerate(timesteps):
        u1 = stim_array[timestep, :n_vectors*stride:stride, 0]
        v1 = stim_array[timestep, :n_vectors*stride:stride, 1]
        u2 = out_array[timestep, :n_vectors*stride:stride, 0]
        v2 = out_array[timestep, :n_vectors*stride:stride, 1]
        axes[i].quiver(x, y, u1, v1, color=colors[0], scale=1, scale_units='xy', angles='xy', label="Stimulus")
        axes[i].quiver(x, y, u2, v2, color=colors[1], scale=1, scale_units='xy', angles='xy', label="Output")
        axes[i].axis("equal")
        axes[i].set_title(f"Vector Field at Timestep {timestep}")
        axes[i].legend()
        axes[i].grid(True)

    for j in range(i+1, len(axes)):
        axes[j].set_visible(False)

    plt.tight_layout()
    if folder_path:
        terminate_plt(folder_path, "vector_field_")
    else:
        plt.show()

# histogram of angular differences
def plot_angle_diff_histogram(df_stim, df_out, timesteps, batch_size=256, folder_path=None, cmap=plt.cm.viridis):
    use_latex()
    angle_stim = get_angles(df_stim, batch_size)
    angle_out = get_angles(df_out, batch_size)
    angle_diff = (angle_stim - angle_out + np.pi) % (2*np.pi) - np.pi
    angle_diff_deg = np.degrees(angle_diff)
    n_plots = len(timesteps)
    n_cols = min(4, n_plots)
    n_rows = (n_plots + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5*n_cols, 4*n_rows))
    axes = np.array(axes).flatten()

    for i, t in enumerate(timesteps):
        counts, bins = np.histogram(angle_diff_deg[t], bins=36, range=(-180, 180))
        norm = Normalize(vmin=counts.min(), vmax=counts.max())
        colors = cmap(norm(counts))
        axes[i].bar(bins[:-1], counts, width=10, color=colors, align='edge')
        axes[i].set_xlabel('Angular Difference (degrees)')
        axes[i].set_ylabel('Count')
        axes[i].set_title(f'Timestep {t}')
        axes[i].grid(True)
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
        plt.colorbar(sm, ax=axes[i], label='Count')

    for j in range(i+1, len(axes)):
        axes[j].set_visible(False)

    plt.tight_layout()
    if folder_path:
        terminate_plt(folder_path, "angle_diff_histogram_")
    else:
        plt.show()

# plot first and second singular values throughout time
def plot_svd_first_second(
    df_output_weights, df_ctxs, folder_path=None, hidden_dim=64, cmap=plt.cm.viridis,
    select_batch=None, batch_size=256, out_dim=2, add_title=False, add_std=True,
    show_legend=True, every_x_ticks=200, cmap_tone=0.5, single_batch=False):
    use_latex()

    # case in which a single batch was saved
    if single_batch:
        weights = df_output_weights.values.reshape(-1, hidden_dim, out_dim)
    else:
        weights = df_output_weights.values.reshape(-1, batch_size, hidden_dim, out_dim)
    
    # --- layout: main axis + small strip below, shared x
    fig = plt.figure(figsize=(10, 4))
    gs = fig.add_gridspec(nrows=2, ncols=1, height_ratios=[6, 0.9], hspace=0)
    
    ax = fig.add_subplot(gs[0, 0])
    cax = fig.add_subplot(gs[1, 0], sharex=ax)
    
    # Make sure x-label from cax doesn't push things apart
    ax.tick_params(axis='x', which='both', labelbottom=False)
    
    colors = [cmap(0.3), cmap(0.7)]  # Two tones from viridis
    
    # --- main plot
    if select_batch is not None or single_batch:
        # Plot single batch
        if single_batch:
            weights_batch = weights
        else:
            weights_batch = weights[:, select_batch, :, :]
        weights_batch = weights_batch.reshape(-1, hidden_dim, 2)
        _, S_t, _ = np.linalg.svd(weights_batch, full_matrices=False)
        ax.plot(S_t[:,0], color=colors[0], label='$\sigma_1$')
        ax.plot(S_t[:,1], color=colors[1], label='$\sigma_2$')
        ymin, ymax = S_t.min(), S_t.max()
    else:
        # Plot mean and std across all batches
        all_S = []
        for b in range(batch_size):
            weights_batch = weights[:,b,:,:]
            weights_batch = weights_batch.reshape(-1, hidden_dim, 2)
            _, S_t, _ = np.linalg.svd(weights_batch, full_matrices=False)
            all_S.append(S_t)
        all_S = np.array(all_S)
        
        S_mean = np.mean(all_S, axis=0)
        S_std = np.std(all_S, axis=0)
        
        ax.plot(S_mean[:,0], color=colors[0], label='Mean $\sigma_1$')
        ax.plot(S_mean[:,1], color=colors[1], label='Mean $\sigma_2$')
        
        if add_std:
            ax.fill_between(np.arange(len(S_mean)),
                          S_mean[:,0] - S_std[:,0],
                          S_mean[:,0] + S_std[:,0],
                          alpha=0.3, color=colors[0])
            ax.fill_between(np.arange(len(S_mean)),
                          S_mean[:,1] - S_std[:,1],
                          S_mean[:,1] + S_std[:,1],
                          alpha=0.3, color=colors[1])
            ymin, ymax = (S_mean - S_std).min(), (S_mean + S_std).max()
        else:
            ymin, ymax = S_mean.min(), S_mean.max()

    # labels/title
    ax.set_ylabel('SV')
    if add_title:
        base = 'First and Second Singular Values'
        if select_batch is not None:
            base += f' (Batch {select_batch})'
        ax.set_title(base)

    # limits
    pad = max((ymax - ymin) * 0.05, 1e-6)
    ax.set_ylim(max(0, ymin - pad), ymax + pad)
    ax.set_xlim(0, len(weights)-1)

    # legend outside (optional)
    if show_legend:
        leg = ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1.0), borderaxespad=0.0)
        fig.subplots_adjust(right=0.82)

    # --- context strip below
    contexts = df_ctxs.iloc[:,0].values
    cax.imshow(contexts.reshape(1, -1),
               aspect='auto',
               cmap='viridis',
               interpolation='nearest',
               extent=[-0.5, len(weights) - 0.5, 0, 1],
               origin='upper')
    plt.subplots_adjust(hspace=0)
    
    cax.set_yticks([])
    cax.set_xlabel('Trial Index (t)')

    # context change lines on both axes
    change_idxs = np.where(contexts[1:] != contexts[:-1])[0]
    max_ctx = max(1, contexts.max())
    if len(change_idxs) < 20:
        for x in change_idxs:
            color = plt.cm.viridis(contexts[x] / max_ctx)
            ax.axvline(x=x, color='gray', linestyle='--', linewidth=2.0)
            cax.axvline(x=x, color='gray', linestyle='--', linewidth=2.0)

    if len(change_idxs) < 20:
        xticks = np.unique(np.r_[0, change_idxs, len(weights)-1])
    else:
        xticks = list(range(0, len(weights), every_x_ticks))

    cax.set_xticks(xticks)
    cax.set_xticklabels(xticks)

    # done
    if folder_path:
        suffix = f"_batch_{select_batch}" if select_batch is not None else "_mean" if not single_batch else "_single_batch"
        terminate_plt(folder_path, "svd_first_second" + suffix)
    else:
        plt.show()

# plot ratio of second to first singular values across time
def plot_svd_ratio(
    df_output_weights, df_ctxs, folder_path=None, hidden_dim=64, cmap=plt.cm.viridis,
    select_batch=None, batch_size=256, out_dim=2, add_title=False, add_std=True,
    show_legend=False, every_x_ticks=200, cmap_tone=0.5, single_batch=False):
    use_latex()

    # case in which a single batch was saved
    if single_batch:
        weights = df_output_weights.values.reshape(-1, hidden_dim, out_dim)
    else:
        weights = df_output_weights.values.reshape(-1, batch_size, hidden_dim, out_dim)
    
    # --- layout: main axis + small strip below, shared x
    fig = plt.figure(figsize=(10, 4))  # remove constrained_layout
    gs = fig.add_gridspec(nrows=2, ncols=1, height_ratios=[6, 0.9], hspace=0)  # force no vertical space
    
    ax = fig.add_subplot(gs[0, 0])
    cax = fig.add_subplot(gs[1, 0], sharex=ax)
    
    # Make sure x-label from cax doesn't push things apart
    ax.tick_params(axis='x', which='both', labelbottom=False)
    
    # --- main plot
    if select_batch is not None:
        # Plot single batch
        if single_batch:
            weights_batch = weights
        else:
            weights_batch = weights[:, select_batch, :, :]
        weights_batch = weights_batch.reshape(-1, hidden_dim, 2)
        _, S_t, _ = np.linalg.svd(weights_batch, full_matrices=False)
        ratio = S_t[:,1] / S_t[:,0]
        ax.plot(ratio, color=cmap(cmap_tone), label=f'σ₂/σ₁, Batch {select_batch}')
        ymin, ymax = ratio.min(), ratio.max()
    else:
        # Plot mean and std across all batches
        ratios = []
        for b in range(batch_size):
            if single_batch:
                weights_batch = weights
            else:
                weights_batch = weights[:,b,:,:]
            weights_batch = weights_batch.reshape(-1, hidden_dim, 2)
            _, S_t, _ = np.linalg.svd(weights_batch, full_matrices=False)
            ratio = S_t[:,1] / S_t[:,0]
            ratios.append(ratio)
        ratios = np.array(ratios)
        ratio_mean = np.mean(ratios, axis=0)
        ratio_std = np.std(ratios, axis=0)
        
        ax.plot(ratio_mean, color=cmap(cmap_tone), label='Mean σ₂/σ₁')
        if add_std:
            ax.fill_between(np.arange(len(ratio_mean)),
                          ratio_mean - ratio_std,
                          ratio_mean + ratio_std,
                          alpha=0.3, color=cmap(cmap_tone), label='\u00b11 Standard Deviation')
            ymin, ymax = (ratio_mean - ratio_std).min(), (ratio_mean + ratio_std).max()
        else:
            ymin, ymax = ratio_mean.min(), ratio_mean.max()

    # labels/title
    ax.set_ylabel('σ₂/σ₁')
    if add_title:
        base = 'Ratio of Second to First Singular Value'
        if select_batch is not None:
            base += f' (Batch {select_batch})'
        ax.set_title(base)

    # limits
    pad = max((ymax - ymin) * 0.05, 1e-6)
    ax.set_ylim(max(0, ymin - pad), min(1, ymax + pad))
    ax.set_xlim(0, len(weights)-1)

    # legend outside (optional)
    if show_legend:
        leg = ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1.0), borderaxespad=0.0)
        fig.subplots_adjust(right=0.82)

    # --- context strip below (single place for x-ticks/label)
    contexts = df_ctxs.iloc[:,0].values
    cax.imshow(contexts.reshape(1, -1),
               aspect='auto',
               cmap='viridis',
               interpolation='nearest',
               extent=[-0.5, len(weights) - 0.5, 0, 1],
               origin='upper')
    plt.subplots_adjust(hspace=0)
    
    cax.set_yticks([])
    cax.set_xlabel('Trial Index (t)')

    # context change lines on both axes
    change_idxs = np.where(contexts[1:] != contexts[:-1])[0]
    max_ctx = max(1, contexts.max())
    if len(change_idxs) < 20:
        for x in change_idxs:
            color = plt.cm.viridis(contexts[x] / max_ctx)
            ax.axvline(x=x, color='gray', linestyle='--', linewidth=2.0)
            cax.axvline(x=x, color='gray', linestyle='--', linewidth=2.0)

    if len(change_idxs) < 20:
        xticks = np.unique(np.r_[0, change_idxs, len(weights)-1])
    else:
        xticks = list(range(0, len(weights), every_x_ticks))

    cax.set_xticks(xticks)
    cax.set_xticklabels(xticks)

    # done
    if folder_path:
        suffix = f"_batch_{select_batch}" if select_batch is not None else "_mean" if not single_batch else "_single_batch"
        terminate_plt(folder_path, "svd_ratio" + suffix)
    else:
        plt.show()

# plot readout weights heatmap
def plot_readout_weights_heatmap(df_output_weights, df_ctxs, folder_path=None, component=0, hidden_dim=64, cmap=plt.cm.viridis,
                                 select_batch=0, batch_size=256, out_dim=2):
    use_latex()
    weights = df_output_weights.values.reshape(-1, batch_size, hidden_dim, out_dim)[:, select_batch, :, :]
    weights = weights.reshape(-1, hidden_dim, 2)
    contexts = df_ctxs.iloc[:,0].values

    fig, ax = plt.subplots(figsize=(16, 6))

    im = ax.imshow(weights[:, :, component].T, aspect='auto', cmap=cmap)
    ax.set_title(f'{"X" if component == 0 else "Y"} Weights Over Time, Batch '+str(select_batch))
    ax.set_ylabel('Hidden Units')
    ax.set_xticklabels([])
    plt.colorbar(im, ax=ax, label='Weight Value')

    divider = make_axes_locatable(ax)
    cax = divider.append_axes("bottom", size="10%", pad=0.05)
    cax.imshow(contexts.reshape(1, -1), aspect='auto', cmap=cmap)
    cax.set_yticks([])

    context_changes = np.where(contexts[1:] != contexts[:-1])[0]
    for change_idx in context_changes:
        next_context = contexts[change_idx + 1]
        color = cmap(next_context / contexts.max())
        ax.axvline(x=change_idx, color=color, linestyle='--', linewidth=2.0)
        cax.axvline(x=change_idx, color=color, linestyle='--', linewidth=2.0)

    cax.set_xticks(context_changes)
    cax.set_xticklabels(context_changes)
    cax.set_xlabel('Timesteps')

    plt.tight_layout()
    if folder_path:
        terminate_plt(folder_path, "readout_weights_heatmap_comp_"+str(component)+"_batch_"+str(select_batch))
    else:
        plt.show()

# plot cumulative changes in readout weights per unit
def plot_readout_weight_changes(df_output_weights, df_ctxs, folder_path=None, component=0, hidden_dim=64, cmap=plt.cm.viridis,
                                select_batch=0, batch_size=256, out_dim=2):
    use_latex()
    weights = df_output_weights.values.reshape(-1, batch_size, hidden_dim, out_dim)[:, select_batch, :, :]
    weights = weights.reshape(-1, hidden_dim, 2)
    contexts = df_ctxs.iloc[:,0].values

    fig, ax = plt.subplots(figsize=(16, 6))

    weight_changes = weights[:,:,component] - weights[0,:,component]

    times = np.arange(0, weights.shape[0])
    colors = cmap(np.linspace(0, 1, weights.shape[1]))
    mean_color = cmap(0.4)

    for unit in range(weights.shape[1]):
        ax.plot(times, weight_changes[:,unit], color=colors[unit], alpha=0.3, linewidth=2.0)
    ax.set_title(f'Cumulative Changes in {"X" if component == 0 else "Y"} Weights Per Unit, Batch '+str(select_batch))
    ax.set_ylabel('Change from Initial Weight')
    ax.set_xticklabels([])
    ax.set_xlim(times.min(), times.max())
    ax.plot(times, np.mean(weight_changes, axis=1), color=mean_color, linewidth=6, label='Mean Change')
    ax.legend()

    divider = make_axes_locatable(ax)
    cax = divider.append_axes("bottom", size="10%", pad=0.05)
    cax.imshow(contexts.reshape(1, -1), aspect='auto', cmap=cmap)
    cax.set_yticks([])

    context_changes = np.where(contexts[1:] != contexts[:-1])[0]
    for change_idx in context_changes:
        next_context = contexts[change_idx + 1]
        color = cmap(next_context / contexts.max())
        ax.axvline(x=change_idx, color=color, linestyle='--', linewidth=2.0)
        cax.axvline(x=change_idx, color=color, linestyle='--', linewidth=2.0)

    cax.set_xticks(context_changes)
    cax.set_xticklabels(context_changes)
    cax.set_xlabel('Timesteps')

    plt.tight_layout()
    if folder_path:
        terminate_plt(folder_path, "readout_weights_cumchange_comp_"+str(component)+"_batch_"+str(select_batch))
    else:
        plt.show()

# plot histogram of dot product bt inputb and stimulus and outputb and output
def plot_boundaries_signs_hist(df_stim, df_out, df_inb, df_outb, batch_size=256, folder_path=None, cmap=plt.cm.viridis):
    select_batch = slice(0, batch_size)
    outb_array = (df_outb.to_numpy().reshape(-1, 256, 2))[:, select_batch, :]
    inb_array = (df_inb.to_numpy().reshape(-1, 256, 2))[:, select_batch, :]
    out_array = (df_out.to_numpy().reshape(-1, 256, 2))[:, select_batch, :]
    stim_array = (df_stim.to_numpy().reshape(-1, 256, 2))[:, select_batch, :]

    # Cosine similarity y-axis
    y1_dot = np.sum(outb_array * out_array, axis=-1)
    y1_norms = np.linalg.norm(outb_array, axis=-1) * np.linalg.norm(out_array, axis=-1) + 1e-12
    y1 = y1_dot / y1_norms
    y2_dot = np.sum(inb_array * out_array, axis=-1)
    y2_norms = np.linalg.norm(inb_array, axis=-1) * np.linalg.norm(out_array, axis=-1) + 1e-12
    y2 = y2_dot / y2_norms

    # Sign of cosine similarity for x-axis
    x_dot = np.sum(stim_array * inb_array, axis=-1)
    x_norms = np.linalg.norm(stim_array, axis=-1) * np.linalg.norm(inb_array, axis=-1) + 1e-12
    x = np.sign(x_dot / x_norms)

    color_pos = cmap(0.85)
    color_neg = cmap(0.15)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    # Output boundaries histogram
    ax1.hist(y1[x > 0], bins=30, alpha=0.7, label='Positive x', color=color_pos)
    ax1.hist(y1[x < 0], bins=30, alpha=0.7, label='Negative x', color=color_neg)
    ax1.set_title('Output Boundaries Distribution')
    ax1.set_xlabel('Boundaries · Output cosine similarity')
    ax1.set_ylabel('Count')
    ax1.legend()

    # Input boundaries histogram
    ax2.hist(y2[x > 0], bins=30, alpha=0.7, label='Positive x', color=color_pos)
    ax2.hist(y2[x < 0], bins=30, alpha=0.7, label='Negative x', color=color_neg)
    ax2.set_title('Input Boundaries Distribution')
    ax2.set_xlabel('Boundaries · Output cosine similarity')
    ax2.set_ylabel('Count')
    ax2.legend()

    plt.tight_layout()
    if folder_path:
        terminate_plt(folder_path, "boundaries_signs_batch_"+str(select_batch))
    else:
        plt.show()

# plot circular vectors along timesteps
def plot_circular_rightvectors_singlebatch(df_output_weights, folder_path, hidden_dim=64, type='First', cmap=plt.cm.viridis,
                                     select_batch=0, batch_size=256, out_dim=2, add_title=False, add_colorbar=True):
    use_latex()
    weights = df_output_weights.values.reshape(-1, batch_size, hidden_dim, out_dim)[:, select_batch, :, :]
    weights = weights.reshape(-1, hidden_dim, 2)
    U_t, S_t, V_t = np.linalg.svd(weights, full_matrices=False)   # Vt is 2×2
    fig, ax = plt.subplots(figsize=(8, 6))
    circle = plt.Circle((0, 0), 1, fill=False, color='gray', linestyle='--')
    ax.add_artist(circle)
    norm = plt.Normalize(0, len(V_t)-1)

    for i in range(len(V_t)):
        if type.lower() == 'first':
            pos = 0
        else:
            pos = 1

        vec = V_t[i,pos]
        ax.quiver(0, 0, vec[0], vec[1],
                angles='xy', scale_units='xy', scale=1,
                color=cmap(norm(i)))

    if add_colorbar:
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])
        plt.colorbar(sm, ax=ax, label='Trial Index (t)')

    ax.set_aspect('equal')
    ax.set_xlim(-1.2, 1.2)
    ax.set_ylim(-1.2, 1.2)
    ax.set_axis_off()
    if add_title:
        ax.set_title(type+' Right Singular Vector in Unit Circle, Batch '+str(select_batch))
    plt.tight_layout()

    if folder_path:
        terminate_plt(folder_path,  f"{type.lower()}_circular_rightvectors_batch_"+str(select_batch)+"_")
    else:
        plt.show()

# plot the boundary vectors along circumference to compare against right singular vectors
def plot_boundaries_singlebatch(df_outboundaries, df_ctxs, folder_path, batch_size=256, cmap=plt.cm.viridis, select_batch=0, out_dim=2, add_title=False, add_legend=False):
    use_latex()
    outb_array = (df_outboundaries.to_numpy().reshape(-1, batch_size, 2))
    unique_vectors = np.unique(outb_array[:,select_batch,:], axis=0)
    
    # Adjust figure size if legend is added
    if add_legend:
        fig, ax = plt.subplots(figsize=(10, 6))  # Wider figure to accommodate legend
    else:
        fig, ax = plt.subplots(figsize=(8, 6))
        
    circle = plt.Circle((0, 0), 1, fill=False, color='gray', linestyle='--')
    ax.add_artist(circle)
    # get unique contexts
    # Get contexts in order of first appearance
    contexts = df_ctxs.iloc[:,select_batch]
    unique_contexts = pd.unique(contexts)
    
    # Map first context to lightest color (0.9) and second to darkest (0.1)
    color_values = [0.0, 1.0]
    
    for i, vec in enumerate(unique_vectors):
        ax.quiver(0, 0, vec[0], vec[1],
                angles='xy', scale_units='xy', scale=1, 
                color=cmap(color_values[i]),
                label=f'Boundary {unique_contexts[i]}')

    ax.set_aspect('equal')
    ax.set_xlim(-1.2, 1.2)
    ax.set_ylim(-1.2, 1.2)
    ax.set_axis_off()
    
    if add_title:
        ax.set_title('Output Boundary Vectors in Unit Circle, Batch '+str(select_batch))
        
    if add_legend:
        # Place legend outside plot on the right
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.tight_layout()  # Adjust layout to prevent legend cutoff

    if folder_path:
        terminate_plt(folder_path, "boundary_vectors_batch_"+str(select_batch)+"_")
    else:
        plt.show()

# scatter plot of angular differences for multiple batches in absolute cosine
def plot_scatter_angular_diff_singlebatch(df_outboundaries, df_output_weights, df_ctxs, folder_path=None, hidden_dim=64, type='First', cmap=plt.cm.viridis,
                                              select_batch=None, batch_size=256, out_dim=2, cmap_tone=0.5, every_x_ticks=200
                                              , add_title=False, add_legend=False):
    use_latex()
    outb_array = df_outboundaries.to_numpy().reshape(-1, batch_size, 2)
    weights = df_output_weights.values.reshape(-1, batch_size, hidden_dim, out_dim)
    
    if select_batch is not None:
        # Single batch case
        weights = weights[:, select_batch, :, :]
        weights = weights.reshape(-1, hidden_dim, 2)
        U_t, S_t, V_t = np.linalg.svd(weights, full_matrices=False)

        T = len(V_t)
        angles = np.zeros(T)
        boundaries = outb_array[:, select_batch, :]  # shape (T, 2)

        for i in range(T):
            v = V_t[i, 0] if type.lower() == 'first' else V_t[i, 1]
            b = boundaries[i]
            cos_sim = np.abs(np.dot(v, b) / (np.linalg.norm(v) * np.linalg.norm(b)))
            angles[i] = np.degrees(np.arccos(np.clip(cos_sim, -1.0, 1.0)))

        # --- layout: main axis + small strip below, shared x
        fig = plt.figure(figsize=(10, 4))  # remove constrained_layout
        gs = fig.add_gridspec(nrows=2, ncols=1, height_ratios=[6, 0.9], hspace=0)  # force no vertical space
        
        ax = fig.add_subplot(gs[0, 0])
        cax = fig.add_subplot(gs[1, 0], sharex=ax)
        
        # Make sure x-label from cax doesn't push things apart
        ax.tick_params(axis='x', which='both', labelbottom=False)

        # --- main plot
        ax.scatter(np.arange(T), angles, color=cmap(cmap_tone))
        ax.set_ylabel('$\cos^{-1}(|CS|)$ (°)')
        if add_title:
            ax.set_title(f'Angular Difference Between Output Boundaries and {type} Singular Vector\n(using absolute cosine), Batch {select_batch}')
        ax.grid(True)
        ax.set_xlim(0, T-1)

        # --- context strip below (single place for x-ticks/label)
        contexts = df_ctxs.iloc[:,0].values
        cax.imshow(contexts.reshape(1, -1),
                  aspect='auto',
                  cmap='viridis',
                  interpolation='nearest',
                  extent=[-0.5, T - 0.5, 0, 1],
                  origin='upper')
        plt.subplots_adjust(hspace=0)
        
        cax.set_yticks([])
        cax.set_xlabel('Trial Index (t)')

        # context change lines on both axes
        change_idxs = np.where(contexts[1:] != contexts[:-1])[0]
        max_ctx = max(1, contexts.max())
        if len(change_idxs) < 20:
            for x in change_idxs:
                color = plt.cm.viridis(contexts[x] / max_ctx)
                ax.axvline(x=x, color='gray', linestyle='--', linewidth=2.0)
                cax.axvline(x=x, color='gray', linestyle='--', linewidth=2.0)

        if len(change_idxs) < 20:
            xticks = np.unique(np.r_[0, change_idxs, T-1])
        else:
            xticks = list(range(0, T, every_x_ticks))

        cax.set_xticks(xticks)
        cax.set_xticklabels(xticks)

    else:
        # Multiple batch case - compute mean and std across all batches
        T = len(weights)
        all_cos_sims = np.zeros((batch_size, T))
        
        for b in range(batch_size):
            weights_batch = weights[:, b, :, :].reshape(-1, hidden_dim, 2)
            U_t, S_t, V_t = np.linalg.svd(weights_batch, full_matrices=False)
            boundaries = outb_array[:, b, :]

            for i in range(T):
                v = V_t[i, 0] if type.lower() == 'first' else V_t[i, 1]
                bound = boundaries[i]
                cos_sim = np.abs(np.dot(v, bound) / (np.linalg.norm(v) * np.linalg.norm(bound)))
                all_cos_sims[b, i] = cos_sim

        mean_cos = np.mean(all_cos_sims, axis=0)
        std_cos = np.std(all_cos_sims, axis=0)

        # --- layout: main axis + small strip below, shared x
        fig = plt.figure(figsize=(10, 4))  # remove constrained_layout
        gs = fig.add_gridspec(nrows=2, ncols=1, height_ratios=[6, 0.9], hspace=0)  # force no vertical space
        
        ax = fig.add_subplot(gs[0, 0])
        cax = fig.add_subplot(gs[1, 0], sharex=ax)
        
        # Make sure x-label from cax doesn't push things apart
        ax.tick_params(axis='x', which='both', labelbottom=False)

        # --- main plot
        ax.plot(mean_cos, color=cmap(cmap_tone), label='Mean |CS|')
        ax.fill_between(np.arange(T), 
                       mean_cos - std_cos,
                       mean_cos + std_cos,
                       alpha=0.3, color=cmap(cmap_tone), label='\u00b11 Standard Deviation')

        # 2D random alignment reference
        ax.axhline(y=0.637, color='gray', linestyle='--', alpha=0.5, label='2D Random Alignment', linewidth=2)
        
        # Set only min, max and 0.637 y-ticks
        ymin, ymax = (mean_cos - std_cos).min(), (mean_cos + std_cos).max()
        ax.set_yticks([ymin, 0.637, 1.0])

        ax.set_ylabel('|CS|')
        if add_title:
            ax.set_title(f'Absolute Cosine Similarity Between Output Boundaries and {type} Singular Vector\nAcross All Batches')
        ax.grid(True)
        ax.set_xlim(0, T-1)
        
        # Legend
        if add_legend:
            ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1.0), borderaxespad=0.0)
            fig.subplots_adjust(right=0.82)

        # --- context strip below (single place for x-ticks/label)
        contexts = df_ctxs.iloc[:,0].values
        cax.imshow(contexts.reshape(1, -1),
                  aspect='auto',
                  cmap='viridis',
                  interpolation='nearest',
                  extent=[-0.5, T - 0.5, 0, 1],
                  origin='upper')
        plt.subplots_adjust(hspace=0)
        
        cax.set_yticks([])
        cax.set_xlabel('Trial Index (t)')

        # context change lines on both axes
        change_idxs = np.where(contexts[1:] != contexts[:-1])[0]
        max_ctx = max(1, contexts.max())
        if len(change_idxs) < 20:
            for x in change_idxs:
                color = plt.cm.viridis(contexts[x] / max_ctx)
                ax.axvline(x=x, color='gray', linestyle='--', linewidth=2.0)
                cax.axvline(x=x, color='gray', linestyle='--', linewidth=2.0)

        if len(change_idxs) < 20:
            xticks = np.unique(np.r_[0, change_idxs, T-1])
        else:
            xticks = list(range(0, T, every_x_ticks))

        cax.set_xticks(xticks)
        cax.set_xticklabels(xticks)

    if folder_path:
        suffix = f"_batch_{select_batch}" if select_batch is not None else "_all_batches"
        terminate_plt(folder_path, f"{type.lower()}_scatter_abs_angle_diff{suffix}")
    else:
        plt.show()

# plot activation matrix
def plot_activation_matrix(df_acts, df_ctxs, folder_path=None, select_batch=0, batch_size=256, hidden_dim=64, cmap=plt.cm.viridis):
    use_latex()
    acts = df_acts.values.reshape(-1, batch_size, hidden_dim)[:, select_batch, :]
    
    # Set plot size and layout
    fig, ax = plt.subplots(figsize=(10, 6))

    # Create heatmap of activation matrix
    sns.heatmap(acts.T, ax=ax, cmap=cmap, cbar=True)
    ax.set_title("Activation Matrix, Batch "+str(select_batch))
    ax.set_xlabel("")
    ax.set_ylabel("Units")
    ax.set_xticklabels([])

    # Add context bar below plot
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("bottom", size="10%", pad=0.01)
    contexts = df_ctxs.iloc[:,0].values
    cax.imshow(contexts.reshape(1, -1), extent=[0, len(acts), 0, 1], aspect='auto', cmap='viridis')
    cax.set_yticks([])

    context_changes = np.where(contexts[1:] != contexts[:-1])[0]
    for change_idx in context_changes:
        next_context = contexts[change_idx + 1]
        color = plt.cm.viridis(next_context / contexts.max())
        ax.axvline(x=change_idx, color=color, linestyle='--', linewidth=2.0)
        cax.axvline(x=change_idx, color=color, linestyle='--', linewidth=2.0)

    cax.set_xticks([0] + list(context_changes) + [len(acts)-1])
    cax.set_xticklabels([0] + list(context_changes) + [len(acts)-1])
    cax.set_xlabel('Timesteps')

    plt.tight_layout()
    
    if folder_path:
        terminate_plt(folder_path, "activation_matrix_batch_"+str(select_batch))
    else:
        plt.show()

# getting sign agreements between readout weights and activations
def compute_sign_agreements(df_output_weights, df_acts, df_stimulus, df_inboundaries, df_ctxs, folder_path=None, batch=None, hidden_dim=64, batch_size=256, out_dim=2, add_title=False, add_std=True, show_legend=False, every_x_ticks=200, cmap_tone=0.5, add_grid=True):
    """Compute sign agreements between readout weights and activations"""
    use_latex()
    
    if batch is not None:
        batches = [batch]
    else:
        batches = range(batch_size)
        
    all_agreements = []
    
    for select_batch in batches:
        # Get readout weights and compute SVD for each timestep
        weights_batch = df_output_weights.values.reshape(-1, batch_size, hidden_dim, out_dim)[:, select_batch, :, :]
        U_t = np.zeros((len(weights_batch), hidden_dim))
        for t in range(len(weights_batch)):
            U, S, V = np.linalg.svd(weights_batch[t], full_matrices=False)
            U_t[t] = U[:, 0]  # Get first singular vector for each timestep

        # Get activations for selected batch
        acts_batch = df_acts.values.reshape(-1, batch_size, hidden_dim)[:, select_batch, :]

        # Compute dot product between top singular vector and activations at each timestep
        alpha_t = np.zeros(len(acts_batch))
        for t in range(len(acts_batch)):
            alpha_t[t] = np.dot(acts_batch[t], U_t[t])

        # Get stimulus and boundaries for selected batch
        stim = df_stimulus.values.reshape(-1, batch_size, 2)[:, select_batch, :]
        inb = df_inboundaries.values.reshape(-1, batch_size, 2)[:, select_batch, :]

        # Compare signs between alpha_t and stim·inb dot product
        sign_agreements = np.zeros(len(alpha_t))
        for t in range(len(alpha_t)):
            alpha_sign = np.sign(alpha_t[t])
            stim_inb_dot = np.dot(stim[t], inb[t])
            stim_inb_sign = np.sign(stim_inb_dot)
            sign_agreements[t] = 1 if alpha_sign == stim_inb_sign else 0

        # Calculate per-context cumulative agreements
        contexts = df_ctxs.iloc[:,0].values
        context_changes = np.where(contexts[1:] != contexts[:-1])[0]
        
        per_context_agreements = np.zeros_like(sign_agreements)
        last_change = 0
        for t in range(len(per_context_agreements)):
            if t in context_changes:
                last_change = t
            per_context_agreements[t] = np.sum(sign_agreements[last_change:t+1])
            
        all_agreements.append(per_context_agreements)

    # --- layout: main axis + small strip below, shared x
    fig = plt.figure(figsize=(10, 4))
    gs = fig.add_gridspec(nrows=2, ncols=1, height_ratios=[6, 0.9], hspace=0)
    
    ax = fig.add_subplot(gs[0, 0])
    cax = fig.add_subplot(gs[1, 0], sharex=ax)
    
    # Make sure x-label from cax doesn't push things apart
    ax.tick_params(axis='x', which='both', labelbottom=False)
    
    # --- main plot
    if batch is not None:
        # Plot single batch
        ax.plot(all_agreements[0], color=plt.cm.viridis(cmap_tone), label=f'Sign Agreements, Batch {batch}')
        ymin, ymax = all_agreements[0].min(), all_agreements[0].max()
    else:
        # Plot mean and std across batches
        agreements_array = np.array(all_agreements)
        mean_agreements = np.mean(agreements_array, axis=0)
        std_agreements = np.std(agreements_array, axis=0)
        
        ax.plot(mean_agreements, color=plt.cm.viridis(cmap_tone), label='Mean Sign Agreements')
        if add_std:
            ax.fill_between(np.arange(len(mean_agreements)),
                          mean_agreements - std_agreements,
                          mean_agreements + std_agreements,
                          alpha=0.3, color=plt.cm.viridis(cmap_tone), label='\u00b11 Standard Deviation')
            ymin, ymax = (mean_agreements - std_agreements).min(), (mean_agreements + std_agreements).max()
        else:
            ymin, ymax = mean_agreements.min(), mean_agreements.max()

    # labels/title
    ax.set_ylabel('Cum. SA')
    if add_title:
        base = 'Sign Agreements Between Readout Weights and Activations'
        if batch is not None:
            base += f' (Batch {batch})'
        ax.set_title(base)

    # limits and grid
    pad = max((ymax - ymin) * 0.05, 1e-6)
    ax.set_ylim(ymin - pad, ymax + pad)
    ax.set_xlim(0, len(df_output_weights)-1)
    if add_grid:
        ax.grid(True)

    # legend outside (optional)
    if show_legend:
        leg = ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1.0), borderaxespad=0.0)
        fig.subplots_adjust(right=0.82)

    # --- context strip below
    contexts = df_ctxs.iloc[:,0].values
    cax.imshow(contexts.reshape(1, -1),
               aspect='auto',
               cmap='viridis',
               interpolation='nearest',
               extent=[-0.5, len(df_output_weights) - 0.5, 0, 1],
               origin='upper')
    plt.subplots_adjust(hspace=0)
    
    cax.set_yticks([])
    cax.set_xlabel('Trial Index (t)')

    # context change lines on both axes
    change_idxs = np.where(contexts[1:] != contexts[:-1])[0]
    max_ctx = max(1, contexts.max())
    if len(change_idxs) < 20:
        for x in change_idxs:
            color = plt.cm.viridis(contexts[x] / max_ctx)
            ax.axvline(x=x, color='gray', linestyle='--', linewidth=2.0)
            cax.axvline(x=x, color='gray', linestyle='--', linewidth=2.0)

    if len(change_idxs) < 20:
        xticks = np.unique(np.r_[0, change_idxs, len(df_output_weights)-1])
    else:
        xticks = list(range(0, len(df_output_weights), every_x_ticks))

    cax.set_xticks(xticks)
    cax.set_xticklabels(xticks)

    # done
    if folder_path:
        suffix = f"_batch_{batch}" if batch is not None else "_mean"
        terminate_plt(folder_path, "sign_agreements" + suffix)
    else:
        plt.show()

# plot eigenspectrum
def plot_eigenspectrum(acts_df_batch, df_diff_rew, df_ctxs, T, hidden_dim,
                      folder_path=None, batch_size=256,
                      cmap=plt.cm.viridis, show_legend=False,
                      every_x_ticks=200, select_batch=None,
                      add_title=False, add_std=False, add_ci=True, cmap_tone=0.5, add_grid=False,
                      ymin_limit=-1, ymax_limit=1):

    use_latex()

    # Convert to NumPy
    arr_acts = acts_df_batch.to_numpy()
    arr_diff_rew = df_diff_rew.to_numpy()
    contexts = df_ctxs.iloc[:, 0].values

    steps = arr_diff_rew.shape[0]
    num_batches = arr_diff_rew.shape[1]
    num_blocks = steps // T

    # Infer shape
    if arr_acts.shape[0] == steps * num_batches and arr_acts.shape[1] == hidden_dim:
        acts_3d = arr_acts.reshape(steps, num_batches, hidden_dim)
    elif arr_acts.shape[0] == steps and arr_acts.shape[1] == hidden_dim * num_batches:
        acts_3d = arr_acts.reshape(steps, num_batches, hidden_dim)
    else:
        raise ValueError(f"Unexpected acts_df_batch shape {arr_acts.shape} "
                         f"for steps={steps}, B={num_batches}, H={hidden_dim}")

    # Block x-axis in block numbers
    block_x = np.arange(num_blocks)

    # Layout
    fig = plt.figure(figsize=(10, 4))
    gs = fig.add_gridspec(nrows=2, ncols=2, height_ratios=[6, 0.9], width_ratios=[20, 1], hspace=0, wspace=0.05)
    ax = fig.add_subplot(gs[0, 0])
    cax = fig.add_subplot(gs[1, 0], sharex=ax)
    cbar_ax = fig.add_subplot(gs[0, 1])  # New axis for colorbar
    ax.tick_params(axis='x', which='both', labelbottom=False)

    # Create custom colormap from 0.3 to 0.7 of viridis
    custom_cmap = plt.cm.viridis(np.linspace(0.3, 0.7, 256))
    custom_cmap = mpl.colors.ListedColormap(custom_cmap)
    norm = plt.Normalize(0, hidden_dim - 1)

    # Compute eigenvalues
    if select_batch is not None:
        # Single batch
        b = select_batch
        acts = acts_3d[:, b, :]
        delta = arr_diff_rew[:, b]
        phi_blocks = acts[:num_blocks*T].reshape(num_blocks, T, hidden_dim)
        delta_blocks = delta[:num_blocks*T].reshape(num_blocks, T)

        all_eigvals = []
        for phi, d in zip(phi_blocks, delta_blocks):
            W = (phi * d[:, None]).T @ phi / T
            W = 0.5 * (W + W.T)
            vals, _ = np.linalg.eigh(W)
            all_eigvals.append(vals)
        all_eigvals = np.stack(all_eigvals)

        for i in range(hidden_dim):
            ax.plot(block_x, all_eigvals[:, i],
                    color=custom_cmap(norm(i)), label=f'λ{i+1}')
        ymin, ymax = all_eigvals.min(), all_eigvals.max()

    else:
        # All batches
        all_batch_eigvals = []
        for b in range(num_batches):
            acts = acts_3d[:, b, :]
            delta = arr_diff_rew[:, b]
            phi_blocks = acts[:num_blocks*T].reshape(num_blocks, T, hidden_dim)
            delta_blocks = delta[:num_blocks*T].reshape(num_blocks, T)

            batch_eigvals = []
            for phi, d in zip(phi_blocks, delta_blocks):
                W = (phi * d[:, None]).T @ phi / T
                W = 0.5 * (W + W.T)
                vals, _ = np.linalg.eigh(W)
                batch_eigvals.append(vals)
            all_batch_eigvals.append(np.stack(batch_eigvals))

        all_batch_eigvals = np.stack(all_batch_eigvals)
        mean_eigvals = np.mean(all_batch_eigvals, axis=0)
        std_eigvals = np.std(all_batch_eigvals, axis=0)
        sem_eigvals = std_eigvals / np.sqrt(num_batches)
        ci_eigvals = 1.96 * sem_eigvals

        for i in range(hidden_dim):
            ax.plot(block_x, mean_eigvals[:, i],
                    color=custom_cmap(norm(i)), label=f'λ{i+1}')
            if add_std:
                ax.fill_between(block_x,
                                mean_eigvals[:, i] - std_eigvals[:, i],
                                mean_eigvals[:, i] + std_eigvals[:, i],
                                color=custom_cmap(norm(i)), alpha=0.2)
            elif add_ci:
                ax.fill_between(block_x,
                                mean_eigvals[:, i] - ci_eigvals[:, i],
                                mean_eigvals[:, i] + ci_eigvals[:, i],
                                color=custom_cmap(norm(i)), alpha=0.2)
                
        if add_std:
            ymin = (mean_eigvals - std_eigvals).min()
            ymax = (mean_eigvals + std_eigvals).max()
        elif add_ci:
            ymin = (mean_eigvals - ci_eigvals).min()
            ymax = (mean_eigvals + ci_eigvals).max()
        else:
            ymin = mean_eigvals.min()
            ymax = mean_eigvals.max()

    # Add colorbar
    cb = mpl.colorbar.ColorbarBase(cbar_ax, cmap=custom_cmap, norm=norm)
    cb.set_label('$\lambda$ Index')
    cb.set_ticks([0, hidden_dim - 1])  # Set ticks at min and max
    cb.set_ticklabels(['1', str(hidden_dim)])  # Set labels for min and max

    # --- Context bar aggregated by block (mode context value per block)
    context_blocks = contexts[:num_blocks*T].reshape(num_blocks, T)
    block_modes = mode(context_blocks, axis=1)[0].flatten()

    cax.imshow(block_modes.reshape(1, -1),
               aspect='auto',
               cmap='viridis',
               interpolation='nearest',
               extent=[-0.5, num_blocks - 0.5, 0, 1],
               origin='upper')

    cax.set_yticks([])
    cax.set_xlabel('Block Index')

    # Context change lines in block coordinates
    change_idxs = np.where(block_modes[1:] != block_modes[:-1])[0]
    max_ctx = max(1, block_modes.max())
    if len(change_idxs) < 20:
        for x in change_idxs:
            ax.axvline(x=x+0.5, color='gray', linestyle='--', linewidth=2.0)
            cax.axvline(x=x+0.5, color='gray', linestyle='--', linewidth=2.0)

    if len(change_idxs) < 20:
        xticks = np.unique(np.r_[0, change_idxs+1, num_blocks-1])
    else:
        xticks = list(range(0, num_blocks, every_x_ticks))
    cax.set_xticks(xticks)
    cax.set_xticklabels(xticks)

    # Limits
    pad = max((ymax - ymin) * 0.05, 1e-6)

    if ymin_limit is None:
        ymin_limit = ymin - pad
    if ymax_limit is None:
        ymax_limit = ymax + pad

    ax.set_ylim(ymin_limit, ymax_limit)
    # add yticks to ax
    ax.set_yticks(list(ax.get_yticks()) + [-0.5, 0.5])
    ax.set_xlim(-0.5, num_blocks - 0.5)

    if add_grid:
        ax.grid(True)

    if show_legend:
        ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1.0), borderaxespad=0.0)
        fig.subplots_adjust(right=0.82)

    if folder_path:
        suffix = f"_batch_{select_batch}" if select_batch is not None else "_mean" + "_T" + str(T) + "_add_ci" + str(add_ci) + "_add_std" + str(add_std)
        terminate_plt(folder_path, "eigenspectrum" + suffix)
    else:
        plt.show()

# plot cosine similarity between eigenspectrum and singular vectors
def plot_cs_eigen_sv(acts_df_batch, df_diff_rew, df_ctxs, df_output_weights, T, hidden_dim, out_dim,
                     folder_path=None, batch_size=256, show_legend=False,
                     every_x_ticks=200, select_batch=None,
                     add_title=False, add_std=False, add_ci=True, cmap_tone=0.7, add_grid=False):

    use_latex()

    # Convert to NumPy
    arr_acts = acts_df_batch.to_numpy()
    arr_diff_rew = df_diff_rew.to_numpy()
    contexts = df_ctxs.iloc[:, 0].values

    steps = arr_diff_rew.shape[0]
    num_batches = arr_diff_rew.shape[1]
    num_blocks = steps // T

    # Infer shape
    if arr_acts.shape[0] == steps * num_batches and arr_acts.shape[1] == hidden_dim:
        acts_3d = arr_acts.reshape(steps, num_batches, hidden_dim)
    elif arr_acts.shape[0] == steps and arr_acts.shape[1] == hidden_dim * num_batches:
        acts_3d = arr_acts.reshape(steps, num_batches, hidden_dim)
    else:
        raise ValueError(f"Unexpected acts_df_batch shape {arr_acts.shape} "
                        f"for steps={steps}, B={num_batches}, H={hidden_dim}")

    # Block x-axis in block numbers
    block_x = np.arange(num_blocks)

    # Layout
    fig = plt.figure(figsize=(10, 4))
    gs = fig.add_gridspec(nrows=2, ncols=1, height_ratios=[6, 0.9], hspace=0)
    ax = fig.add_subplot(gs[0, 0])
    cax = fig.add_subplot(gs[1, 0], sharex=ax)
    ax.tick_params(axis='x', which='both', labelbottom=False)

    # Create custom colormap from specified tone
    custom_cmap = plt.cm.viridis(np.linspace(cmap_tone-0.2, cmap_tone+0.2, 256))
    custom_cmap = mpl.colors.ListedColormap(custom_cmap)

    if select_batch is not None:
        # Single batch analysis
        b = select_batch
        acts = acts_3d[:, b, :]
        delta = arr_diff_rew[:, b]
        weights = df_output_weights.values.reshape(-1, num_batches, hidden_dim, out_dim)[:, b, :, :]

        cosine_sims = []
        for t in range(num_blocks):
            phi = acts[t*T:(t+1)*T]
            d = delta[t*T:(t+1)*T]
            W = (phi * d[:, None]).T @ phi / T
            W = 0.5 * (W + W.T)
            
            vals, vecs = np.linalg.eigh(W)
            idx = np.argmax(np.abs(vals))
            v = vecs[:, idx]
            v = v / np.linalg.norm(v)
            
            U, _, _ = np.linalg.svd(weights[t*T], full_matrices=False)
            sv = U[:, 0]
            
            cosine_sims.append(np.abs(np.dot(v, sv)))
            
        ax.plot(block_x, cosine_sims, color=custom_cmap(0.5))
        ymin, ymax = min(cosine_sims), max(cosine_sims)

    else:
        # All batches analysis
        all_batch_cosines = []
        for b in range(num_batches):
            acts = acts_3d[:, b, :]
            delta = arr_diff_rew[:, b]
            weights = df_output_weights.values.reshape(-1, num_batches, hidden_dim, out_dim)[:, b, :, :]
            
            batch_cosines = []
            for t in range(num_blocks):
                phi = acts[t*T:(t+1)*T]
                d = delta[t*T:(t+1)*T]
                W = (phi * d[:, None]).T @ phi / T
                W = 0.5 * (W + W.T)
                
                vals, vecs = np.linalg.eigh(W)
                idx = np.argmax(np.abs(vals))
                v = vecs[:, idx]
                v = v / np.linalg.norm(v)
                
                U, _, _ = np.linalg.svd(weights[t*T], full_matrices=False)
                sv = U[:, 0]
                
                batch_cosines.append(np.abs(np.dot(v, sv)))
            all_batch_cosines.append(batch_cosines)

        all_batch_cosines = np.array(all_batch_cosines)
        mean_cosines = np.mean(all_batch_cosines, axis=0)
        std_cosines = np.std(all_batch_cosines, axis=0)
        sem_cosines = std_cosines / np.sqrt(num_batches)
        ci_cosines = 1.96 * sem_cosines

        ax.plot(block_x, mean_cosines, color=custom_cmap(0.5), label='Mean')
        if add_std:
            ax.fill_between(block_x, 
                          mean_cosines - std_cosines,
                          mean_cosines + std_cosines,
                          color=custom_cmap(0.5), alpha=0.2)
        elif add_ci:
            ax.fill_between(block_x,
                          mean_cosines - ci_cosines,
                          mean_cosines + ci_cosines,
                          color=custom_cmap(0.5), alpha=0.2)

        if add_std:
            ymin = (mean_cosines - std_cosines).min()
            ymax = (mean_cosines + std_cosines).max()
        elif add_ci:
            ymin = (mean_cosines - ci_cosines).min()
            ymax = (mean_cosines + ci_cosines).max()
        else:
            ymin = mean_cosines.min()
            ymax = mean_cosines.max()

    # Context bar
    context_blocks = contexts[:num_blocks*T].reshape(num_blocks, T)
    block_modes = mode(context_blocks, axis=1)[0].flatten()

    cax.imshow(block_modes.reshape(1, -1),
               aspect='auto',
               cmap='viridis',
               interpolation='nearest',
               extent=[-0.5, num_blocks - 0.5, 0, 1],
               origin='upper')

    cax.set_yticks([])
    cax.set_xlabel('Block Index')

    # Context change lines
    change_idxs = np.where(block_modes[1:] != block_modes[:-1])[0]
    if len(change_idxs) < 20:
        for x in change_idxs:
            ax.axvline(x=x+0.5, color='gray', linestyle='--', linewidth=2.0)
            cax.axvline(x=x+0.5, color='gray', linestyle='--', linewidth=2.0)

    if len(change_idxs) < 20:
        xticks = np.unique(np.r_[0, change_idxs+1, num_blocks-1])
    else:
        xticks = list(range(0, num_blocks, every_x_ticks))
    cax.set_xticks(xticks)
    cax.set_xticklabels(xticks)

    # Reference line at 0.637
    ax.axhline(y=0.1, color='gray', linestyle='--', label='Random Alignment')

    # Limits and labels
    pad = max((ymax - ymin) * 0.05, 1e-6)
    ax.set_ylim(0, 1)
    ax.set_xlim(-0.5, num_blocks - 0.5)
    ax.set_ylabel('|CS|')
    ax.set_yticks(list(ax.get_yticks()))

    if add_grid:
        ax.grid(True)
    else:
        ax.axhline(y=0.5, color='gray', linestyle='--')

    if show_legend:
        ax.legend()

    if add_title:
        ax.set_title('PC vs. Top Left-Singular Vector Alignment')

    if folder_path:
        suffix = f"_batch_{select_batch}" if select_batch is not None else "_mean" + "_T" + str(T) + "_add_ci" + str(add_ci) + "_add_std" + str(add_std)
        terminate_plt(folder_path, "eigen_sv_cs" + suffix)
    else:
        plt.show()

# plot eigenvalue sums across blocks
def plot_mu(acts_df_batch, df_diff_rew, df_gamma, df_lr, df_ctxs, T, hidden_dim,
            folder_path=None, batch_size=256, show_legend=True,
            every_x_ticks=200, select_batch=None,
            add_title=False, add_std=False, add_ci=True, cmap_tone=0.3, add_grid=False
            , cmap=plt.cm.viridis, ymin_limit=None, ymax_limit=None):

    use_latex()

    # Convert to NumPy
    arr_acts = acts_df_batch.to_numpy()
    arr_diff_rew = df_diff_rew.to_numpy()
    contexts = df_ctxs.iloc[:, 0].values
    gamma = df_gamma.values.reshape(-1)
    lr = df_lr.values.reshape(-1)

    steps = arr_diff_rew.shape[0]
    num_batches = arr_diff_rew.shape[1]
    num_blocks = steps // T

    # Infer shape
    if arr_acts.shape[0] == steps * num_batches and arr_acts.shape[1] == hidden_dim:
        acts_3d = arr_acts.reshape(steps, num_batches, hidden_dim)
    elif arr_acts.shape[0] == steps and arr_acts.shape[1] == hidden_dim * num_batches:
        acts_3d = arr_acts.reshape(steps, num_batches, hidden_dim)
    else:
        raise ValueError(f"Unexpected acts_df_batch shape {arr_acts.shape} "
                        f"for steps={steps}, B={num_batches}, H={hidden_dim}")

    # Layout
    fig = plt.figure(figsize=(10, 4))
    gs = fig.add_gridspec(nrows=2, ncols=1, height_ratios=[6, 0.9], hspace=0)
    ax = fig.add_subplot(gs[0, 0])
    cax = fig.add_subplot(gs[1, 0], sharex=ax)
    ax.tick_params(axis='x', which='both', labelbottom=False)

    # Create custom colormap
    colors = [cmap(cmap_tone), cmap(cmap_tone-0.2)]  # Two distinct colors for eigenvalues
    
    if select_batch is not None:
        # Single batch analysis
        b = select_batch
        acts = acts_3d[:, b, :]
        delta = arr_diff_rew[:, b]
        
        start_sums = np.zeros((num_blocks, 2))
        for t in range(num_blocks):
            phi = acts[t*T:(t+1)*T]
            d = delta[t*T:(t+1)*T]
            W = (phi * d[:, None]).T @ phi / T
            W = 0.5 * (W + W.T)
            
            #vals, _ = np.linalg.eigh(W)
            #sorted_idx = np.argsort(np.abs(vals))[::-1]
            #vals = vals[sorted_idx][:2]
            
            #t0 = t * T
            #start_sums[t] = gamma[t0] + lr[t0] * vals
            vals, _ = np.linalg.eigh(W)
            idx = np.argsort(vals)[::-1]   # by λ (not abs)
            lam_top = vals[idx][:2]
            t0 = t * T
            mu_top = gamma[t0] + lr[t0] * lam_top

            start_sums[t] = mu_top


        for i in range(2):
            ax.plot(range(num_blocks), start_sums[:, i], color=colors[i], 
                   label=f'|λ|_{i+1}')
        ymin, ymax = start_sums.min(), start_sums.max()

    else:
        # All batches analysis
        all_batch_sums = np.zeros((num_batches, num_blocks, 2))
        for b in range(num_batches):
            acts = acts_3d[:, b, :]
            delta = arr_diff_rew[:, b]
            
            for t in range(num_blocks):
                phi = acts[t*T:(t+1)*T]
                d = delta[t*T:(t+1)*T]
                W = (phi * d[:, None]).T @ phi / T
                W = 0.5 * (W + W.T)
                
                #vals, _ = np.linalg.eigh(W)
                #sorted_idx = np.argsort(np.abs(vals))[::-1]
                #vals = vals[sorted_idx][:2]
                
                #t0 = t * T
                #all_batch_sums[b, t] = gamma[t0] + lr[t0] * vals
                vals, _ = np.linalg.eigh(W)
                idx = np.argsort(vals)[::-1]   # by λ (not abs)
                lam_top = vals[idx][:2]
                t0 = t * T
                mu_top = gamma[t0] + lr[t0] * lam_top

                all_batch_sums[b, t] = mu_top

        mean_sums = np.mean(all_batch_sums, axis=0)
        std_sums = np.std(all_batch_sums, axis=0)
        sem_sums = std_sums / np.sqrt(num_batches)
        ci_sums = 1.96 * sem_sums

        for i in range(2):
            ax.plot(range(num_blocks), mean_sums[:, i], color=colors[i], 
                   label=f'|λ|_{i+1}')
            if add_std:
                ax.fill_between(range(num_blocks),
                              mean_sums[:, i] - std_sums[:, i],
                              mean_sums[:, i] + std_sums[:, i],
                              color=colors[i], alpha=0.2)
            elif add_ci:
                ax.fill_between(range(num_blocks),
                              mean_sums[:, i] - ci_sums[:, i],
                              mean_sums[:, i] + ci_sums[:, i],
                              color=colors[i], alpha=0.2)

        if add_std:
            ymin = (mean_sums - std_sums).min()
            ymax = (mean_sums + std_sums).max()
        elif add_ci:
            ymin = (mean_sums - ci_sums).min()
            ymax = (mean_sums + ci_sums).max()
        else:
            ymin = mean_sums.min()
            ymax = mean_sums.max()

    # Context bar
    context_blocks = contexts[:num_blocks*T].reshape(num_blocks, T)
    block_modes = mode(context_blocks, axis=1)[0].flatten()

    cax.imshow(block_modes.reshape(1, -1),
               aspect='auto',
               cmap='viridis',
               interpolation='nearest',
               extent=[-0.5, num_blocks - 0.5, 0, 1],
               origin='upper')

    cax.set_yticks([])
    cax.set_xlabel('Block Index')

    # Context change lines
    change_idxs = np.where(block_modes[1:] != block_modes[:-1])[0]
    if len(change_idxs) < 20:
        for x in change_idxs:
            ax.axvline(x=x+0.5, color='gray', linestyle='--', linewidth=2.0)
            cax.axvline(x=x+0.5, color='gray', linestyle='--', linewidth=2.0)

    if len(change_idxs) < 20:
        xticks = np.unique(np.r_[0, change_idxs+1, num_blocks-1])
    else:
        xticks = list(range(0, num_blocks, every_x_ticks))
    cax.set_xticks(xticks)
    cax.set_xticklabels(xticks)

    # Limits and labels
    pad = max((ymax - ymin) * 0.05, 1e-6)

    if ymin_limit is None:
        ymin_limit = ymin - pad
    if ymax_limit is None:
        ymax_limit = ymax + pad
    ax.set_ylim(ymin_limit, ymax_limit)

    ax.set_xlim(-0.5, num_blocks - 0.5)
    ax.set_ylabel(r'$\mu_i$')

    if add_grid:
        ax.grid(True)
    else:
        ax.axhline(y=1.000, color='gray', linestyle='--')

    if show_legend:
        ax.legend()

    if add_title:
        ax.set_title('Block-Start Sums of Top Two Eigenvalues')

    if folder_path:
        suffix = f"_batch_{select_batch}" if select_batch is not None else "_mean" + "_T" + str(T) + "_add_ci" + str(add_ci) + "_add_std" + str(add_std)
        terminate_plt(folder_path, "mu_plot" + suffix)
    else:
        plt.show()
    return mean_sums, std_sums, ci_sums

# def plot norm_mu dependence
def plot_norm_mu_dependence(acts_df_batch, df_diff_rew, df_gamma, df_lr, df_output_weights, df_ctxs, T, hidden_dim,
                          folder_path=None, batch_size=256, show_legend=True,
                          every_x_ticks=200, select_batch=None,
                          add_title=False, add_std=False, add_ci=True, cmap_tone=0.7, add_grid=False,
                          cmap=plt.cm.viridis, add_legend=False):
    """Plot dependence of weight norm changes on mu values"""
    use_latex()

    # Convert to NumPy
    arr_acts = acts_df_batch.to_numpy()
    arr_diff_rew = df_diff_rew.to_numpy()
    arr_weights = df_output_weights.to_numpy().reshape(-1, batch_size, hidden_dim, 2)
    contexts = df_ctxs.iloc[:, 0].values
    gamma = df_gamma.values.reshape(-1)
    lr = df_lr.values.reshape(-1)

    steps = arr_diff_rew.shape[0]
    num_batches = batch_size
    num_blocks = steps // T

    # Infer shape
    if arr_acts.shape[0] == steps * num_batches and arr_acts.shape[1] == hidden_dim:
        acts_3d = arr_acts.reshape(steps, num_batches, hidden_dim)
    elif arr_acts.shape[0] == steps and arr_acts.shape[1] == hidden_dim * num_batches:
        acts_3d = arr_acts.reshape(steps, num_batches, hidden_dim)
    else:
        raise ValueError(f"Unexpected acts_df_batch shape {arr_acts.shape} "
                        f"for steps={steps}, B={num_batches}, H={hidden_dim}")

    # Layout
    fig = plt.figure(figsize=(10, 6))
    ax = plt.gca()

    # Compute running average window size
    window_size = T // 10

    if select_batch is not None:
        # Single batch analysis
        b = select_batch
        acts = acts_3d[:, b, :]
        delta = arr_diff_rew[:, b]
        weights = arr_weights[:, b, :]
        weight_norms = np.linalg.norm(weights, axis=2)

        mu_values = np.zeros(num_blocks)
        norm_changes = np.zeros(num_blocks)

        for t in range(num_blocks):
            # Compute mu
            phi = acts[t*T:(t+1)*T]
            d = delta[t*T:(t+1)*T]
            W = (phi * d[:, None]).T @ phi / T
            W = 0.5 * (W + W.T)
            
            vals, _ = np.linalg.eigh(W)
            idx = np.argsort(vals)[::-1]
            lam_max = vals[idx][0]
            t0 = t * T
            mu_values[t] = gamma[t0] + lr[t0] * lam_max

            # Compute norm changes
            if t < num_blocks - 1:
                block_norms = weight_norms[t*T:(t+1)*T]
                start_avg = np.mean(block_norms[:window_size])
                end_avg = np.mean(block_norms[-window_size:])
                norm_changes[t] = (end_avg - start_avg) / start_avg

        X = mu_values[:-1]
        y = norm_changes[:-1]

    else:
        # All batches analysis
        mu_values = np.zeros((num_batches, num_blocks))
        norm_changes = np.zeros((num_batches, num_blocks))

        for b in range(num_batches):
            acts = acts_3d[:, b, :]
            delta = arr_diff_rew[:, b]
            weights = arr_weights[:, b, :]
            weight_norms = np.linalg.norm(weights, axis=2)

            for t in range(num_blocks):
                # Compute mu
                phi = acts[t*T:(t+1)*T]
                d = delta[t*T:(t+1)*T]
                W = (phi * d[:, None]).T @ phi / T
                W = 0.5 * (W + W.T)
                
                vals, _ = np.linalg.eigh(W)
                idx = np.argsort(vals)[::-1]
                lam_max = vals[idx][0]
                t0 = t * T
                mu_values[b, t] = gamma[t0] + lr[t0] * lam_max

                # Compute norm changes
                if t < num_blocks - 1:
                    block_norms = weight_norms[t*T:(t+1)*T]
                    start_avg = np.mean(block_norms[:window_size])
                    end_avg = np.mean(block_norms[-window_size:])
                    norm_changes[b, t] = (end_avg - start_avg) / start_avg

        X = mu_values[:, :-1].flatten()
        y = norm_changes[:, :-1].flatten()

    # Split points based on y values
    positive_mask = y > 0
    ax.scatter(X[positive_mask], y[positive_mask], alpha=0.5, 
              color=cmap(cmap_tone), label=r'$\Delta L_2(W) \geq 0$')
    ax.scatter(X[~positive_mask], y[~positive_mask], alpha=0.5,
              color=cmap(cmap_tone-0.4), label=r'$\Delta L_2(W) < 0$')
    # Fit linear regression
    reg = np.polyfit(X, y, 1)
    reg_line = np.poly1d(reg)
    x_zero = -reg[1]/reg[0] if reg[0] != 0 else 0  # Find x where y=0: ax + b = 0 -> x = -b/a
    
    # Plot regression line and zero crossing
    x_range = np.linspace(X.min(), X.max(), 100)
    ax.plot(x_range, reg_line(x_range), '--', color='k', alpha=0.8)
    ax.axvline(x=x_zero, color='gray', linestyle='--', alpha=0.5)
    ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)

    # Labels and formatting
    ax.set_xlabel(r'$\mu_{\mathrm{max}}$')
    ax.set_ylabel(r'$\Delta L_2(W)$')
    
    if add_title:
        ax.set_title('Weight Norm Changes vs Maximum Eigenvalue Sum')
    
    if add_grid:
        ax.grid(True)
        
    if add_legend:
        ax.legend()

    if folder_path:
        suffix = f"_batch_{select_batch}_window_{T}" if select_batch is not None else "_mean_window_" + str(T)
        terminate_plt(folder_path, "norm_mu_dependence" + suffix)
    else:
        plt.show()

    return mu_values, norm_changes

# plot losses -- given a dict of losses in array, together with corresponding legends, plot them
def plot_losses(losses: dict, legends: list, folder_path=None, add_title=False, add_grid=True, add_legend=True, small_font=14, medium_font=16, big_font=18):
    use_latex()
    fig, ax = plt.subplots(figsize=(10, 5))

    cmap = plt.cm.viridis
    colors = cmap(np.linspace(0.3, 0.5, len(losses)))
    
    # Plot each loss curve
    for i, (key, loss) in enumerate(losses.items()):
        ax.plot(loss, label=legends[i], color=colors[i], alpha=0.7)

    if add_legend:
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=small_font)

    if add_grid:
        ax.grid(True)

    # add gray line at y = 0.693 -- RANDOM bce loss
    ax.axhline(y=0.693, color='gray', linestyle='--', alpha=0.5, label='Random BCE Loss')
    
    # put size of x and y ticks to medium_font
    ax.tick_params(axis='both', which='major', labelsize=small_font)
        
    ax.set_xlabel('Iteration Index', fontsize=medium_font)
    ax.set_ylabel('Loss', fontsize=medium_font)
    
    if add_title:
        ax.set_title('Training Losses', fontsize=big_font)
    
    if folder_path:
        terminate_plt(folder_path, "losses")
    else:
        plt.show()

# plot losses -- given a dict of losses in array, together with corresponding legends, plot them
def plot_accs(losses: dict, legends: list, folder_path=None, add_title=False, add_grid=True, add_legend=True, small_font=14, medium_font=16, big_font=18):
    use_latex()
    fig, ax = plt.subplots(figsize=(10, 5))

    cmap = plt.cm.viridis
    colors = cmap(np.linspace(0.3, 0.5, len(losses)))
    
    # Plot each loss curve
    for i, (key, loss) in enumerate(losses.items()):
        ax.plot(loss, label=legends[i], color=colors[i], alpha=0.7)

    if add_legend:
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=small_font)

    if add_grid:
        ax.grid(True)

    # add gray line at y = 0.693 -- RANDOM bce loss
    ax.axhline(y=0.5, color='gray', linestyle='--')
    ax.axhline(y=0.7, color='gray', linestyle='--')
    
    # put size of x and y ticks to medium_font
    ax.tick_params(axis='both', which='major', labelsize=small_font)
        
    ax.set_xlabel('Iteration Index', fontsize=medium_font)
    ax.set_ylabel('$\\text{acc}^{\\text{ema}}$', fontsize=medium_font)
    
    if add_title:
        ax.set_title('Training Accuracy', fontsize=big_font)
    
    if folder_path:
        terminate_plt(folder_path, "accs")
    else:
        plt.show()

# get timesteps
def get_default_timesteps(args):
    default_timesteps = [0, 300, 700, 1100]
    if args.timesteps is None:
        timesteps = default_timesteps
    else:
        timesteps = list(map(int, args.timesteps))
    return timesteps

# centralized dataset loader
def load_datasets(args):
    dfs = {}
    paths = {
        'acc': "acc",
        'ctxs': "ctxs", 
        'vs': "vs",
        'stimuli': "stimuli",
        'outputs': "outputs",
        'output_weights': "output_weights",
        'active_in_boundaries': "active_in_boundaries",
        'active_out_boundaries': "active_out_boundaries",
        'acts': "acts",
        'gammas': "gammas",
        'lrs': "lrs",
        'rewards': "rewards",
    }

    paths_iter = {
        'acc_iter': "accs_iter",
        'output_weights_iter': "output_weights_iter",
        'acts_iter': "acts_iter",
        'rewards_iter': "rewards_iter",
        'vs_iter': "vs_iter",
        'gammas_iter': "gammas_iter",
        'lrs_iter': "lrs_iter"
    }

    # Load iteration-specific accuracy files if iter argument exists
    if hasattr(args, 'iter') and args.iter is not None:
        try:
            print(f"Loading iteration {args.iter} accuracy file")
            dfs['ctxs'] = get_clean_df(f"{args.results_folder}/ctxs", sep=args.sep)
            for key, fname in paths_iter.items():
                dfs[key+'_'+str(args.iter)] = get_clean_df(f"{args.results_folder}/{fname}_{args.iter}", sep=args.sep)
            dfs['diff_rew_iter_'+str(args.iter)] = dfs['rewards_iter_'+str(args.iter)]-dfs['vs_iter_'+str(args.iter)]

        except FileNotFoundError:
            print(f"Warning: Could not find accuracy file for iteration {args.iter}")
    else:
        # Load standard dataframes
        for key, fname in paths.items():
            try:
                dfs[key] = get_clean_df(f"{args.results_folder}/{fname}", sep=args.sep)
            except FileNotFoundError:
                pass
        dfs['diff_rew'] = dfs['rewards']-dfs['vs']

    dfs['timesteps'] = get_default_timesteps(args)
    return dfs

# helper for weight plots
def generate_weight_plots(args, dfs, path):
    df_output_weights = dfs.get('output_weights')
    df_outboundaries = dfs.get('active_out_boundaries')
    df_inboundaries = dfs.get('active_in_boundaries')
    df_ctxs = dfs.get('ctxs')
    df_outputs = dfs.get('outputs')

    if df_output_weights is None or df_outboundaries is None or df_ctxs is None:
        return

    plot_svd_first_second(df_output_weights, df_ctxs, path, args.hidden_dim, select_batch=args.select_batch,
                                     batch_size=args.batch_size, out_dim=args.out_dim)
    plot_svd_ratio(df_output_weights, df_ctxs, path, args.hidden_dim, select_batch=args.select_batch)
    plot_cosine_similarity(df_outboundaries, df_outputs, df_ctxs, path, name='outb_out_', select_timestep=args.select_timestep)
    plot_cosine_similarity(df_inboundaries, df_outputs, df_ctxs, path, name='inb_out_', select_timestep=args.select_timestep)
    plot_boundaries_singlebatch(df_outboundaries, path, select_batch=args.select_batch,
                                     batch_size=args.batch_size, out_dim=args.out_dim)

    for name in ['First', 'Second']:
        plot_circular_rightvectors_singlebatch(df_output_weights, path, hidden_dim=args.hidden_dim,
                                               type=name, select_batch=args.select_batch, batch_size=args.batch_size, out_dim=args.out_dim)
        plot_scatter_angular_diff_singlebatch(df_outboundaries, df_output_weights, df_ctxs, path, hidden_dim=args.hidden_dim, 
                                              type=name, select_batch=args.select_batch, batch_size=args.batch_size, out_dim=args.out_dim)
        
    # generate weight plots for heatmap and cumulative changes
    for component in [0, 1]:
        plot_readout_weights_heatmap(df_output_weights, df_ctxs, path, component, args.hidden_dim, cmap=plt.cm.viridis, select_batch=args.select_batch,
                                     batch_size=args.batch_size, out_dim=args.out_dim)
        plot_readout_weight_changes(df_output_weights, df_ctxs, path, component, args.hidden_dim, cmap=plt.cm.viridis, select_batch=args.select_batch,
                                     batch_size=args.batch_size, out_dim=args.out_dim)

# creating dispatchers
def create_plot_dispatcher():
    return {
        'ctxs_acc': lambda args, dfs, path: plot_ctxs_acc(
            dfs['ctxs'].iloc[:, args.select_batch if args.select_batch is not None else 0],
            dfs['acc'].iloc[:, args.select_batch if args.select_batch is not None else 0],
            path,
            add_cap=args.add_cap,
        ),

        'cosine_similarity_outb_out': lambda args, dfs, path:
            plot_cosine_similarity(dfs['active_out_boundaries'], dfs['outputs'], dfs['ctxs'], path, name='outb_out_', select_timestep=args.select_timestep),
        
        'svd_ratio': lambda args, dfs, path: plot_svd_ratio(dfs['output_weights'], dfs['ctxs'], path, args.hidden_dim, select_batch=args.select_batch, single_batch=args.single_batch),
        
        'plot_scatter_angular_diff_singlebatch': lambda args, dfs, path: plot_scatter_angular_diff_singlebatch(dfs['active_out_boundaries'], dfs['output_weights'], dfs['ctxs'], path, args.hidden_dim, type='First', select_batch=args.select_batch, batch_size=args.batch_size, out_dim=args.out_dim),
        
        'plot_circular_rightvectors_singlebatch': lambda args, dfs, path: plot_circular_rightvectors_singlebatch(dfs['output_weights'], path, hidden_dim=args.hidden_dim,
                                               type='First', select_batch=args.select_batch, batch_size=args.batch_size, out_dim=args.out_dim, add_title=False),

        'plot_boundaries_singlebatch': lambda args, dfs, path: plot_boundaries_singlebatch(dfs['active_out_boundaries'], dfs['ctxs'], path, select_batch=args.select_batch, batch_size=args.batch_size, out_dim=args.out_dim, add_title=False, add_legend=True),
        
        'cumulative_sign_agreements': lambda args, dfs, path: compute_sign_agreements(
            dfs['output_weights'], dfs['acts'], dfs['stimuli'], dfs['active_in_boundaries'], dfs['ctxs'], folder_path=path, batch=args.select_batch, hidden_dim=args.hidden_dim, batch_size=args.batch_size, out_dim=args.out_dim
        ),

        'plot_classification_angle_histogram': lambda args, dfs, path: plot_classification_angle_histogram(
            dfs['acts'], dfs['active_out_boundaries'], dfs['active_in_boundaries'], dfs['ctxs'], folder_path=path, batch_size=args.batch_size, hidden_dim=args.hidden_dim
        ),

        'ctxs_acc_iter': lambda args, dfs, path: (
            plot_ctxs_acc(
                dfs['ctxs'].iloc[:, args.select_batch if args.select_batch is not None else 0],
                dfs[f'accs_iter_{args.iter}'].iloc[:, args.select_batch if args.select_batch is not None else 0],
                path,
                add_cap=args.add_cap,
            ) if not dfs[f'accs_iter_{args.iter}'].empty else None
        ),

        'svd_ratio_iter': lambda args, dfs, path: plot_svd_ratio(dfs['output_weights_iter_'+str(args.iter)], dfs['ctxs'], path, args.hidden_dim, select_batch=args.select_batch, single_batch=args.single_batch),

        'plot_rpe': lambda args, dfs, path: plot_rpe(dfs['diff_rew'], dfs['ctxs'], args.window_size, path, cmap=plt.cm.viridis, add_stabilization_line=False),

        'vs': lambda args, dfs, path: (
            plot_vs(dfs['vs'], dfs['ctxs'], path),
            #plot_vs_heatmap(dfs['vs'], path)
        ),
        
        'weight_norms': lambda args, dfs, path: plot_weight_norms(dfs['output_weights'], dfs['ctxs'], path, args.hidden_dim, select_batch=args.select_batch, batch_size=args.batch_size, out_dim=args.out_dim, cmap_tone=args.cmap_tone),
        
        'svd_first_second': lambda args, dfs, path: plot_svd_first_second(dfs['output_weights'], dfs['ctxs'], path, args.hidden_dim, select_batch=args.select_batch, batch_size=args.batch_size, out_dim=args.out_dim, cmap_tone=args.cmap_tone),
        
        'eigenspectrum': lambda args, dfs, path: plot_eigenspectrum(dfs['acts'], dfs['diff_rew'], dfs['ctxs'], T=args.window_size, hidden_dim=args.hidden_dim, folder_path=path, add_grid=args.add_grid, select_batch=args.select_batch, show_legend=False, add_ci=args.add_ci, add_std=args.add_std, cmap_tone=args.cmap_tone, ymin_limit=args.ymin_limit, ymax_limit=args.ymax_limit),
        
        'eigenspectrum_iter': lambda args, dfs, path: plot_eigenspectrum(dfs['acts_iter_'+str(args.iter)], dfs['diff_rew_iter_'+str(args.iter)], dfs['ctxs'], T=args.window_size, add_grid=args.add_grid, hidden_dim=args.hidden_dim, folder_path=path, select_batch=args.select_batch, show_legend=False, add_ci=args.add_ci, add_std=args.add_std, ymin_limit=args.ymin_limit, ymax_limit=args.ymax_limit),
        
        'eigen_sv_cs': lambda args, dfs, path: plot_cs_eigen_sv(dfs['acts'], dfs['diff_rew'], dfs['ctxs'], dfs['output_weights'], args.window_size, args.hidden_dim, args.out_dim, folder_path=path, add_grid=args.add_grid, select_batch=args.select_batch, show_legend=False, add_ci=args.add_ci, add_std=args.add_std),
        
        'plot_mu': lambda args, dfs, path: plot_mu(dfs['acts'], dfs['diff_rew'], dfs['gammas'], dfs['lrs'], dfs['ctxs'], T=args.window_size, hidden_dim=args.hidden_dim, folder_path=path, add_grid=args.add_grid, select_batch=args.select_batch, show_legend=False, add_ci=args.add_ci, add_std=args.add_std, cmap_tone=args.cmap_tone, ymin_limit=args.ymin_limit, ymax_limit=args.ymax_limit),

        'plot_mu_iter': lambda args, dfs, path: plot_mu(dfs['acts_iter_'+str(args.iter)], dfs['diff_rew_iter_'+str(args.iter)], dfs['gammas_iter_'+str(args.iter)], dfs['lrs_iter_'+str(args.iter)], dfs['ctxs'], T=args.window_size, hidden_dim=args.hidden_dim, folder_path=path, add_grid=args.add_grid, select_batch=args.select_batch, show_legend=False, add_ci=args.add_ci, add_std=args.add_std, cmap_tone=args.cmap_tone, ymin_limit=args.ymin_limit, ymax_limit=args.ymax_limit),
        
        'plot_norm_mu_dependence': lambda args, dfs, path: plot_norm_mu_dependence(dfs['acts'], dfs['diff_rew'], dfs['gammas'], dfs['lrs'], dfs['output_weights'], dfs['ctxs'], T=args.window_size, hidden_dim=args.hidden_dim, folder_path=path, add_grid=args.add_grid, select_batch=args.select_batch, show_legend=False, add_ci=args.add_ci, add_std=args.add_std, cmap_tone=args.cmap_tone, add_legend=args.add_legend),
                
        'stim_out': lambda args, dfs, path: [
            plot_angle_diff_histogram(dfs['stimuli'], dfs['outputs'], folder_path=path, timesteps=dfs['timesteps']),
            plot_polar_hist_angle_diff(dfs['stimuli'], dfs['outputs'], dfs['timesteps'], folder_path=path),
            plot_cosine_similarity(dfs['stimuli'], dfs['outputs'], dfs['ctxs'], folder_path=path, select_timestep=args.select_timestep),
            plot_angular_error(dfs['stimuli'], dfs['outputs'], folder_path=path),
            plot_vector_field(dfs['stimuli'], dfs['outputs'], folder_path=path, timesteps=dfs['timesteps'])
        ],

        'weights': lambda args, dfs, path: generate_weight_plots(args, dfs, path),

        'signs_boundaries': lambda args, dfs, path: plot_boundaries_signs_hist(
            dfs['stimuli'], dfs['outputs'],
            dfs['active_in_boundaries'], dfs['active_out_boundaries'],
            args.batch_size, path
        ),

        'activation_matrix': lambda args, dfs, path: plot_activation_matrix(
            dfs['acts'], dfs['ctxs'], folder_path=path, select_batch=args.select_batch, batch_size=args.batch_size, hidden_dim=args.hidden_dim, cmap=plt.cm.viridis
        )
    }

def create_filename_plot_dispatcher():
    return {
        'hist_angles': lambda df, args, dfs, path, name: plot_histogram_angles(
            df, dfs['timesteps'], folder_path=path, name=name
        ),
        'polar_2d_hist': lambda df, args, dfs, path, name: plot_polar_2dhistogram(
            df, dfs['timesteps'], folder_path=path, name=name
        ),
        'polar_2d_boundaries': lambda df, args, dfs, path, name: plot_polar_2d_boundaries(
            df, dfs['stimuli'], dfs['active_in_boundaries'], dfs['active_out_boundaries'],
            name=name, timesteps=dfs['timesteps'], select_batch=args.select_batch, batch_size=args.batch_size, folder_path=path
        ),
        '3d_hist': lambda df, args, dfs, path, name: plot_3d_histogram_angles(
            df, folder_path=path, name=name
        ),
        'animate_polar_2d': lambda df, args, dfs, path, name: animate_polar_histogram(
            df, name=name, folder_path=path, max_frames=50
        )
    }

# --- Argument Parser ---
def parse_data_args():
    parser = argparse.ArgumentParser(description="Arguments for plotting.")
    parser.add_argument('--results_folder', type=str, help="Path to results folder")
    parser.add_argument("--sep", default='\t', type=str, help="Separator in data files")
    parser.add_argument("--plots_folder", default="plots", help="Basename for plots folder.")
    parser.add_argument("--timesteps", nargs='*', type=int, help="Timesteps to visualize.")
    parser.add_argument("--type_plot", nargs='*', default=['all'], help="Which plots to generate.")
    parser.add_argument("--filenames", nargs='*', default=['outputs', 'movs'], help="File types to be plotted.")
    parser.add_argument("--select_batch", type=int, default=None, help="Batch to observe.")
    parser.add_argument("--hidden_dim", type=int, default=64, help="Hidden dimension.")
    parser.add_argument("--batch_size", type=int, default=256, help="Batch size.")
    parser.add_argument("--out_dim", type=int, default=2, help="Output dimensions of readout.")
    parser.add_argument("--select_timestep", type=int, default=None, help="Timestep to observe.")
    parser.add_argument("--large_font", type=int, default=18, help="Font size for plots.")
    parser.add_argument("--medium_font", type=int, default=16, help="Font size for plots.")
    parser.add_argument("--small_font", type=int, default=14, help="Font size for plots.")
    parser.add_argument("--dpi", type=int, default=150, help="DPI for plots.")
    parser.add_argument("--bold_axes", default=False, type=bool, help="Make axes bold.")
    parser.add_argument("--grid", default=False, type=bool, help="Add grid to plots.")
    parser.add_argument("--cmap_tone", default=0.5, type=float, help="Tone of cmap for plots.")
    parser.add_argument('--add_grid', dest='add_grid', action='store_true', help="Add grid to plots.")
    parser.add_argument('--add_cap', dest='add_cap', action='store_true', help="Add performance cap to plots.")
    parser.add_argument('--add_colorbar', dest='add_colorbar', action='store_true', help="Add colorbar to plots.")
    parser.add_argument('--add_legend', dest='add_legend', action='store_true', help="Add legend to plots.")
    parser.add_argument('--add_title', dest='add_title', action='store_true', help="Add title to plots.")
    parser.add_argument("--single_batch", default=False, type=bool, help="Whether or not to plot a single batch.")
    parser.add_argument("--iter", default=None, type=int, help="Iteration to plot.")
    parser.add_argument("--window_size", default=20, type=int, help="Window size for reward prediction error.")
    parser.add_argument('--add_ci', dest='add_ci', action='store_true')
    parser.add_argument('--add_std', dest='add_std', action='store_true')
    parser.add_argument('--add_stabilization_line', dest='add_stabilization_line', action='store_true')
    parser.add_argument('--ymin_limit', default=None, type=float, help="Minimum y-axis limit.")
    parser.add_argument('--ymax_limit', default=None, type=float, help="Maximum y-axis limit.")
    return parser.parse_args()

# --- Main Plot Runner ---
def generate_plots():
    args = parse_data_args()
    if args.plots_folder is None:
        folder_path = make_folder_unique(f"{args.results_folder}/{args.plots_folder}")
    else:
        folder_path = make_folder_existing(args.plots_folder)
        print(f"Plots will be saved to {folder_path}")
    dfs = load_datasets(args)
    PLOT_DISPATCH = create_plot_dispatcher()
    FILENAME_PLOT_DISPATCH = create_filename_plot_dispatcher()
    set_font_sizes(args.large_font, args.medium_font, args.small_font)
    set_dpi(args.dpi)

    # options for plots
    if args.bold_axes:
        make_axes_bold()
    if args.grid:
        add_grid()

    if True:
        # Handle global plot types
        for plot_type in args.type_plot:
            if plot_type == 'all':
                for fn in PLOT_DISPATCH.values():
                    fn(args, dfs, folder_path)
                break
            elif plot_type in PLOT_DISPATCH:
                if plot_type == 'plot_mu_iter':
                    mean_sums, _, _ = PLOT_DISPATCH['plot_mu_iter'](args, dfs, folder_path)
                    return mean_sums
                else:
                    PLOT_DISPATCH[plot_type](args, dfs, folder_path)

        # Handle filename-specific plots
        for name in args.filenames:
            try:
                df = get_clean_df(f"{args.results_folder}/{name}", sep=args.sep)
                for plot_type in args.type_plot:
                    if plot_type == 'all':
                        for fn in FILENAME_PLOT_DISPATCH.values():
                            fn(df, args, dfs, folder_path, name)
                        break
                    elif plot_type in FILENAME_PLOT_DISPATCH:
                        FILENAME_PLOT_DISPATCH[plot_type](df, args, dfs, folder_path, name)
            except FileNotFoundError:
                print(f"Warning: Could not find file {name}")
                continue

# main script function
# TODO: make slightly more generalizable
if __name__ == "__main__":
    generate_plots()