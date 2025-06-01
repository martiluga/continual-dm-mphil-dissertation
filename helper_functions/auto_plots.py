# importing necessary packages
import matplotlib as mpl
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from .utils import make_folder

# defining functions
def use_latex():
    # use latex rendering for plots
    mpl.rcParams.update({
        'text.usetex': False,
        'font.family': 'serif'
    })
    # define a common colormap
    mpl.rcParams['axes.prop_cycle'] = plt.cycler(color=plt.cm.tab10.colors)

# TODO: Fill this out to plot basic data structures
def plot_basic(df, use_latex = True):
    return False

# TODO: use the retrieval of segments from custom metrics to avoid repetition
def plot_ctxs_acc(df, plot_dir:str, filename:str, use_latex=True):
    # color code according to contexts
    unique_ctxs = df['ctxs'].unique()
    colors = plt.cm.tab10(np.linspace(0, 1, len(unique_ctxs)))
    color_dict = dict(zip(unique_ctxs, colors))

    # track which ctxs we've labeled (so we label each once)
    labeled_ctxs = set()
    if use_latex:
        use_latex()

    start = 0
    for i in range(1, len(df)):
        if df['ctxs'].iloc[i] != df['ctxs'].iloc[i - 1]:
            ctx = df['ctxs'].iloc[i - 1]
            segment = df.iloc[start:i+1]
            plt.plot(
                segment.index,
                segment['acc'],
                color=color_dict[ctx],
                label=f'ctx {ctx}' if ctx not in labeled_ctxs else None
            )
            labeled_ctxs.add(ctx)
            start = i

    # plot final segment
    ctx = df['ctxs'].iloc[-1]
    segment = df.iloc[start:]
    plt.plot(
        segment.index,
        segment['acc'],
        color=color_dict[ctx],
        label=f'ctx {ctx}' if ctx not in labeled_ctxs else None
    )

    # add legend and labels
    plt.xlabel("Index")
    plt.ylabel("Accuracy")
    plt.title("Accuracy Colored by Context")
    plt.legend(title="Context")
    plt.save(plot_dir+'/'+filename)
    plt.show()