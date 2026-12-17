"""estilo dos graficos e cores fixas por classe"""
import matplotlib.pyplot as plt

CORES = {'N': '#257de0', 'S': '#f47230', 'V': '#00b894', 'F': '#f2a600'}  # sempre a mesma cor pra mesma classe
NOMES = {'N': 'N (normal)', 'S': 'S (supraventricular)', 'V': 'V (ventricular)', 'F': 'F (fusao)'}


def estilo():
    plt.rcParams.update({
        'figure.dpi': 110, 'savefig.dpi': 160, 'savefig.bbox': 'tight',
        'axes.spines.top': False, 'axes.spines.right': False,
        'axes.edgecolor': '#999999', 'axes.labelcolor': '#333333',
        'xtick.color': '#666666', 'ytick.color': '#666666',
        'axes.grid': True, 'grid.color': '#e6e6e6', 'grid.linewidth': 0.8,
        'axes.titlesize': 11, 'axes.titleweight': 'bold', 'font.size': 10,
        'legend.frameon': False, 'lines.linewidth': 2,
    })
