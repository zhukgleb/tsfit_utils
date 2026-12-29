import numpy as np
from model import Model
from pathlib import Path
from config_loader import tsfit_output, tsfit_linemasks
import os
import sys


def model_path():
    if len(sys.argv) < 2:
        output_dir = os.listdir(tsfit_output)
        time_creation = []
        for files in output_dir:
            time_creation.append(os.path.getmtime(tsfit_output / Path(files)))

        newest_file_index = time_creation.index(max(time_creation))
        newest_file = (
            tsfit_output / Path(output_dir[newest_file_index]) / Path("0.spec")
        )
        return newest_file.parent
    else:
        return tsfit_output / Path(sys.argv[1])


if __name__ == "__main__":
    path2data = model_path()
    m = Model(path2data, clear=False)
    data = m.model_data
    print(f"RAW model have a {len(data)} lines")
    m = Model(path2data)
    data = m.model_data
    print(f"Clean model have a {len(data)} lines")
    mask = np.column_stack(
        (
            data["wave_center"].to_numpy().astype(float),
            data["wave_start"].to_numpy().astype(float),
            data["wave_end"].to_numpy().astype(float),
        )
    )
    path2mask = tsfit_linemasks / Path("all") / Path("last_clean.txt")
    np.savetxt(path2mask, mask)
    print(f"linelist saves as: {path2mask}")
