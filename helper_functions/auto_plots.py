# importing necessary packages
import matplotlib as mpl
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from .utils import make_folder, make_folder_unique
from .data_parser import get_2d_coords, get_clean_df
import matplotlib.gridspec as gridspec
import argparse

# defining functions
def use_latex():
    # use latex rendering for plots
    mpl.rcParams.update({
        'text.usetex': False,
        'font.family': 'serif'
    })

# TODO: Fill this out to plot basic data structures
def plot_basic(df, use_latex = True):
    return False

# function that terminates and saves plot if filepath is given
def terminate_plt(folder_path, plot_type:str):
    plt.tight_layout()
    if folder_path:
        plt.savefig(folder_path+"/"+plot_type+".png")
    plt.show()
    plt.close()

# get the number of subplots for a list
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
def plot_ctxs_acc(ctxs_df, accs_df, folder_path=None, cmap=plt.cm.viridis):
    use_latex()
    ctxs = ctxs_df.to_numpy().flatten()
    accs = accs_df.to_numpy().flatten()
    unique_ctxs = np.unique(ctxs)
    color_dict = dict(zip(unique_ctxs, cmap(np.linspace(0, 1, len(unique_ctxs)))))

    fig, ax = plt.subplots(figsize=(10, 4))
    start = 0
    for i in range(1, len(ctxs)):
        if ctxs[i] != ctxs[i-1]:
            ax.plot(range(start, i+1), accs[start:i+1], color=color_dict[ctxs[i-1]])
            start = i
    ax.plot(range(start, len(ctxs)), accs[start:], color=color_dict[ctxs[-1]])

    ax.set_xlabel("Timestep (t)")
    ax.set_ylabel("Accuracy")
    ax.set_title("Accuracy Colored by Context")

    terminate_plt(folder_path, "plot_ctxs_accs")

# plot histograms with angles
def plot_histogram_angles(movement_df, timesteps, folder_path=None, batch_size=256, cmap=plt.cm.viridis, vertical=True):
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

    terminate_plt(folder_path, "plot_histogram_angles")

# this gives out a 3d histogram with angles
def plot_3d_histogram_angles(movement_df, folder_path=None, batch_size=256, bin_size=10, cmap=plt.cm.viridis):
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

    terminate_plt(folder_path, "plot_3d_histogram_angles")

# plot polar histogram
def plot_polar_2dhistogram(movement_df, timesteps, folder_path=None, cmap=plt.cm.viridis):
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

    terminate_plt(folder_path, "plot_polar_2dhistogram")
    
# get timesteps
def get_default_timesteps(args):
    default_timesteps = [300, 700, 1100]
    if args.timesteps is None:
        timesteps = default_timesteps
    else:
        timesteps = list(map(int, args.timesteps))
    return timesteps

# argument parser
def parse_data_args():
    parser = argparse.ArgumentParser(description="Arguments for plotting.")
    parser.add_argument('--results_folder', type=str, help="Path to results folder")
    parser.add_argument("--sep", required=False, default='\t', type=str, help="Type of separator used in the file")
    parser.add_argument("--plots_folder", type=str, default="plots", help="Basename for plots folder.")
    parser.add_argument("--timesteps", nargs='*', type=int, help="Specify timesteps to visualize.")
    parser.add_argument("--type_plot", nargs='*', default=['all'], help="Specify plot types to generate. Use 'all' or list of types.")
    return parser.parse_args()

# main script function
# TODO: make slightly more generalizable
if __name__ == "__main__":
    args = parse_data_args()
    # default args
    folder_path = make_folder_unique(args.results_folder + "/" + args.plots_folder)

    # TODO: make this better so I don't have to call it several times
    df_movs = get_clean_df(args.results_folder+"/movs", sep=args.sep)
    df_accs = get_clean_df(args.results_folder+"/acc", sep=args.sep)
    df_ctxs = get_clean_df(args.results_folder+"/ctxs", sep=args.sep)

    # choose plot type
    if 'ctxs_acc' in args.type_plot or 'all' in args.type_plot:
        plot_ctxs_acc(df_ctxs, df_accs, folder_path)
    if 'hist_angles' in args.type_plot or 'all' in args.type_plot:
        timesteps = get_default_timesteps(args)
        plot_histogram_angles(df_movs, timesteps, folder_path)
        timesteps = get_default_timesteps(args)
    if 'polar_2d_hist' in args.type_plot or 'all' in args.type_plot:
        plot_polar_2dhistogram(df_movs, timesteps, folder_path)
    if '3d_hist' in args.type_plot or 'all' in args.type_plot:
        plot_3d_histogram_angles(df_movs, folder_path)
