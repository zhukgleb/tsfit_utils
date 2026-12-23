import numpy as np
from model import Model
from pathlib import Path
from config_loader import tsfit_output
import os
import sys


def file_path():
    if len(sys.argv) < 2:
        output_dir = os.listdir(tsfit_output)
        time_creation = []
        for files in output_dir:
            time_creation.append(os.path.getmtime(tsfit_output / Path(files)))

        newest_file_index = time_creation.index(max(time_creation))
        newest_file = tsfit_output /  Path(output_dir[newest_file_index]) /  Path("0.spec")
        return newest_file
    else:
        return Path(sys.argv[1])


path2data = file_path()
path2model = path2data.parent
m = Model(path2model)
