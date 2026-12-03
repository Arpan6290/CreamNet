#all_dataset.py
from collections import defaultdict
from pathlib import Path
import h5py
import numpy as np
import torch
from torch_geometric.data import Data, InMemoryDataset


class MolecularHDF5Dataset(InMemoryDataset):
    def __init__(self, path_to_hdf5: str | Path, transform=None):
        super().__init__(root="./",transform=transform,pre_transform=None,pre_filter=None,)
        self.path_to_hdf5 = path_to_hdf5
        if self.path_to_hdf5:
            self.data, self.slices = self.from_hdf5(self.path_to_hdf5)
        else:
            self.data, self.slices = Data(), defaultdict(dict, {})

    @staticmethod
    def from_hdf5(fp: str | Path):
        data = {}
        slices = {}
        with h5py.File(fp, "r") as f:
            for key in f["data"].keys():
                np_arrays = {
                    "data": f["data"][key][:],
                    "slices": f["slices"][key][:],
                }
                # Convert uint64 back to int64
                for prop, val in np_arrays.items():
                    if val.dtype == np.uint64:
                        np_arrays[prop] = val.astype(np.int64)
                # Automatically detect string datasets
                if np_arrays["data"].dtype.kind in {"S", "O", "U"}:
                    strings = [
                        s.decode("utf-8") if isinstance(s, bytes) else str(s)
                        for s in np_arrays["data"]
                    ]
                    data[key] = strings
                    slices[key] = torch.from_numpy(np_arrays["slices"])
                else:
                    data[key] = torch.from_numpy(np_arrays["data"])
                    slices[key] = torch.from_numpy(np_arrays["slices"])

        return Data.from_dict(data), defaultdict(dict, slices)

    def to_hdf5(self, fp: str | Path):
        """Save the data and slices of the dataset to an HDF5 file."""
        with h5py.File(fp, "w") as f:
            data_group = f.create_group("data")
            slices_group = f.create_group("slices")
            for key, value in self._data.items():
                # Tensor → NumPy
                if isinstance(value, torch.Tensor):
                    value = value.numpy()
                # Python list → handle string lists explicitly
                elif isinstance(value, list):
                    if all(isinstance(x, (str, bytes)) for x in value):
                        value = np.asarray(value,dtype=h5py.string_dtype(encoding="utf-8"))
                    else:
                        value = np.asarray(value)

                # Convert int64 → uint64
                if isinstance(value, np.ndarray) and value.dtype == np.int64:
                    value = value.astype(np.uint64)

                data_group.create_dataset(key, data=value)
                # Save slices
                slice_value = self.slices[key].numpy()

                if slice_value.dtype == np.int64:
                    slice_value = slice_value.astype(np.uint64)

                slices_group.create_dataset(key, data=slice_value)