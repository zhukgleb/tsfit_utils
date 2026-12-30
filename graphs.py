import scienceplots
import matplotlib.pyplot as plt
import numpy as np


def simple_lbl_graph(metallicity, chi, ratio, spectra_name, save=False):
    with plt.style.context("science"):
        fig, ax = plt.subplots()
        ax.scatter(metallicity, chi, label="Metallicity value")
        ax.plot(
            (np.mean(metallicity), np.mean(metallicity)),
            (-10, max(chi) + 10),
            color="black",
            alpha=0.5,
            ls="-.",
            label=f"Mean metallicity value: {np.mean(metallicity)}",
        )
        ax.set_title(f"Metallicity ratio {ratio} of {spectra_name}")
        ax.legend()
        if save:
            plt.savefig("scatter.pdf")
        else:
            plt.show()


def three_d_lbl_graph(model):
    pass
