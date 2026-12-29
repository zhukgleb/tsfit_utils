from pathlib import Path
import pandas as pd
import numpy as np
from typing import Union


class Model:
    def __init__(self, path2model: str | Path, clear=True):
        self.path2model = (
            Path(path2model) if isinstance(path2model, str) else path2model
        )
        self.path2output = self.path2model / "output"
        self.path2fit = self.path2model / "fitlist.txt"
        print(self.path2fit)
        self.clear = clear
        fitlist = self.fitlist_data
        self.spectra_names = fitlist[:, 0]
        print(self.spectra_names)
        self.spectra_num = int(len(self.spectra_names))
        self.spectra_teff = fitlist[:, 2]
        self.spectra_logg = fitlist[:, 3]
        try:
            self.spectra_feh = fitlist[:, 4]
        except IndexError:
            self.spectra_feh = [0 for x in self.spectra_names]

    def _read_and_parse_file(self, file_path: Path) -> pd.DataFrame:
        with open(file_path, "r") as f:
            lines = [line.strip() for line in f if line.strip()]

        if not lines:
            return pd.DataFrame()

        data = [line.split() for line in lines]

        header = data[0]
        if header[0].startswith("#"):  # for fitlist file case
            header[0] = header[0][1:]

        num_columns = len(header)
        data_rows = data[1:]

        filtered_data = [row for row in data_rows if len(row) == num_columns]
        print(len(filtered_data))

        return pd.DataFrame(filtered_data, columns=header)

    @property
    def model_data(self) -> pd.DataFrame | list[Union[np.ndarray, list]]:
        full_data = self._read_and_parse_file(self.path2output)
        if self.clear:
            full_data["chi_squared"] = pd.to_numeric(full_data["chi_squared"])
            full_data = full_data.loc[
                (full_data["flag_error"] == "00000000")
                & (full_data["chi_squared"] < 10)
            ]

        if self.spectra_num > 1:
            print("output file is compicated")
            """
            May be a not so good idea use numpy arrays for this, but....
            it's my code
            """
            n_of_lines = int((len(full_data) / self.spectra_num))
            data_cube = []
            start_index = 0
            end_index = n_of_lines
            try:
                for s_name in range(self.spectra_num):
                    data_cube.append(full_data[start_index:end_index])
                    start_index = end_index
                    end_index = start_index + n_of_lines
            except TypeError:
                print("Output file is broken")
                breakpoint()

            models_data = []
            for params in range(len(data_cube)):
                models_data.append(
                    [
                        self.spectra_teff[params],
                        self.spectra_logg[params],
                        self.spectra_feh[params],
                    ]
                )

            return [data_cube, self.spectra_names, models_data]
        else:
            print("file is simple")
            return full_data

    @property
    def fitlist_data(self) -> np.ndarray:
        return np.genfromtxt(self.path2fit, dtype=str)
        # return self._read_and_parse_file(self.path2fit)

    # self.spectra_teff = fitlist.values[:, 2]
    # self.spectra_logg = fitlist.values[:, 3]
    # try:
    #    self.spectra_feh = fitlist.values[:, 4]
    # except IndexError:
    #    self.spectra_feh = [0 for x in self.spectra_names]


if __name__ == "__main__":
    from list_cleaner import model_path

    m = Model(model_path())
    d = m.model_data
