import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import median_abs_deviation
from math import floor, ceil
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.colors import LogNorm


def mean_vmic(pd_data: pd.DataFrame | list, object="star"):
    wavelenght = pd_data["wave_center"].values
    wavelenght = [float(wavelenght[x]) for x in range(len(wavelenght))]
    errors = pd_data["chi_squared"].values
    errors = [float(errors[x]) for x in range(len(errors))]

    if np.argwhere(pd_data.columns.values == "Microturb") != -1:  # Check the pyright!
        column_data = pd_data["Microturb"].values
        column_data = [float(column_data[x]) for x in range(len(column_data))]
        column_data_median = np.median(column_data)
        with plt.style.context("science"):
            fig, ax = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
            fig.suptitle(r"$V_{mic}$ estimation of " + object)
            ax[0].set_title(r"$V_{mic}$ variation")
            ax[0].scatter(wavelenght, column_data, color="black", alpha=0.9)
            ax[0].errorbar(wavelenght, column_data, errors, marker="o", ls=" ")
            ax[0].set_xlim((5000, 7000))
            # draw a medion line
            ax[0].plot(
                (wavelenght[0], wavelenght[-1]),
                (column_data_median, column_data_median),
                ls="dashed",
                color="crimson",
                lw=2,
                label=r"median $V_{mic}$ value",
            )
            ax[0].set_xlabel(r"Wavelegth, \AA")
            ax[1].set_ylabel(r"$V_{mic}$, K")
            print(f"Median teff: {column_data_median}")

            lower = np.percentile(column_data, 5, axis=0)
            upper = np.percentile(column_data, 95, axis=0)
            lower_p = np.percentile(column_data, 16)
            upper_p = np.percentile(column_data, 84)

            print(
                f"percentile is \n lower:{lower_p} \n upper: {upper_p} \n std: {np.std(column_data)}"
            )
            ax[0].fill_between(
                wavelenght,
                lower,
                upper,
                color="blue",
                alpha=0.2,
                label=r"$3\sigma$",
            )
            ax[0].fill_between(
                wavelenght,
                lower_p,
                upper_p,
                color="navy",
                alpha=0.7,
                label=r"$\sigma$",
            )
            ax[1].set_title(r"$V_{mic}$ histogram")
            ax[1].hist(
                column_data,
                bins=15,
                orientation="horizontal",
                color="black",
                alpha=0.7,
            )
            ax[1].set_xlabel("N")
            ax[0].legend()
            plt.tight_layout()
            plt.show()
