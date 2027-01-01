import scienceplots
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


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


def three_d_lbl_graph(model: pd.DataFrame, ratio: str, spectra_names: list, save=False):
    with plt.style.context(["science"]):
        fig = plt.figure(figsize=(4, 4))
        ax = fig.add_subplot(projection="3d")

        yticks = range(len(model))
        cmap = plt.cm.plasma_r

        clouds = []
        all_distances = []
        for i in range(len(yticks)):
            xs = model[i][ratio].to_numpy(float)
            ys = model[i]["chi_squared"].to_numpy(float)

            mean_x = xs.mean()
            distances = np.abs(xs - mean_x)

            clouds.append((i, xs, ys, distances))
            all_distances.append(distances)

        all_distances = np.concatenate(all_distances)
        norm = plt.Normalize(vmin=all_distances.min(), vmax=all_distances.max())

        for i, xs, ys, distances in clouds:
            colors = cmap(norm(distances))
            ax.scatter(xs, ys, zs=yticks[i], zdir="y", color=colors, alpha=0.8)

        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_zlabel("Z")
        ax.set_xlim((-1, 1))
        ax.set_zlim((0, 10))
        ax.set_ylim((0, len(model)))

        ax.set_yticks(yticks)

        sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=ax, shrink=0.6, pad=0.1)
        cbar.set_label(f"|delta {ratio}| from mean")

        if save:
            plt.savefig("3d_scatter.pdf")
        else:
            plt.show()

