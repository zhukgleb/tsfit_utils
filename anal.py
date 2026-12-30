from pathlib import Path
from model import Model
from list_cleaner import model_path
import pandas as pd
import numpy as np
from collections import defaultdict
from graphs import simple_lbl_graph, three_d_lbl_graph


def lbl_analysis(model: pd.DataFrame | list, plot=False, save=False):
    all_ratio = [
        "Fe_H",
        "Al_Fe",
        "Ba_Fe",
        "Ca_Fe",
        "Co_Fe",
        "Cr_Fe",
        "Eu_Fe",
        "H_Fe",
        "Li_Fe",
        "Mg_Fe",
        "Na_Fe",
        "Ni_Fe",
        "O_Fe",
        "Si_Fe",
        "Sr_Fe",
        "Ti_Fe",
        "Y_Fe",
    ]

    result_dic = defaultdict(dict)

    # multi-fit scenario
    if type(model) == list:
        spectra_list = model[1]
        m = model[0]
        columns = m[0].columns
        include_ratio = []
        # which ration include into model?
        for i in range(len(columns)):
            try:
                all_ratio.index(columns[i])
                include_ratio.append(columns[i])
            except ValueError:
                pass

        for i in range(len(m)):
            print(f"spectra {spectra_list[i]}")
            for ratio in include_ratio:
                mean_r = np.mean(m[i][ratio].to_numpy(float))
                result_dic[str(spectra_list[i])][ratio] = mean_r
                print(f"ratio {ratio} : {mean_r}")
            print(f"{'-' * 20}")

    # one spectrum fit scenario
    elif type(model) == pd.DataFrame:
        include_ratio = []
        columns = model.columns
        for i in range(len(columns)):
            try:
                all_ratio.index(columns[i])
                include_ratio.append(columns[i])
            except ValueError:
                pass

        for ratio in include_ratio:
            mean_r = np.mean(model[ratio].to_numpy(float))
            result_dic[ratio] = mean_r
            print(f"ratio {ratio} : {mean_r}")

        spectra_name = model["specname"][0]
        simple_lbl_graph(
            model[ratio].to_numpy(float),
            model["chi_squared"].to_numpy(float),
            ratio,
            spectra_name,
        )
    #        def simple_lbl_graph(metallicity, chi, ratio, spectra_name, save=False):

    print(result_dic.items())


def teff_analysis(model: pd.DataFrame):
    pass


def logg_analysis(model: pd.DataFrame):
    pass


def mols_analysis(model: pd.DataFrame):
    pass


if __name__ == "__main__":
    m = Model(model_path())
    d = m.model_data
    # print(d[0][1])
    lbl_analysis(d)
