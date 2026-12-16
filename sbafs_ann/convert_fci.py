#!/usr/bin/env python
# -*- coding: utf-8 -*-
# Copyright (c) 2024- sbaf_ann developers
#
# This file is part of sbaf_ann.
#
# atrain_match is free software: you can redistribute it and/or modify it
# under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# atrain_match is distributed in the hope that it will be useful, but
# WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
# General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with atrain_match.  If not, see <http://www.gnu.org/licenses/>.

import numpy as np
import os
from sbafs_ann.train_sbaf_nn_lib import apply_network
from sbafs_ann.sbaf_ann_lib import read_nn_config
from sbafs_ann.convert_vgac import get_error_estimate
import xarray as xr
import netCDF4
import time

PPS_TAGS_TO_FCI_NAME = {
    "ch_r06": "vis_06",
    "ch_r09": "vis_08",
    "ch_r13": "nir_13",
    "ch_r16": "nir_16",
    "ch_r22": "nir_22",
    "ch_tb37": "ir_38",
    "ch_tb85": "ir_87",
    "ch_tb11": "ir_105",
    "ch_tb12": "ir_123",
    # Not used yet:
    "ch_tb67": "wv_63",
    "ch_tb73": "wv_73",
    "ch_tb97": "ir_97",
    "ch_tb133": "ir_133",
    "ch_r05": "vis_05",
    "ch_r04": "vis_04",
    "ch_r0914": "vis_09",
    "sunzenith": "sunzenith",
}

NN_SBAF_FCI_TO_METEOSAT10 = {
    
    "NN_v1": {
        "cfg_file_day": "ch11_satz_max_95_SUNZ_0_80_tdiff_120_sec_20261130.yaml",
        "cfg_file_night": "ch8_satz_max_95_SUNZ_90_180_tdiff_120_sec_20261130.yaml",
        "cfg_file_twilight": "ch11_satz_max_95_SUNZ_80_89_tdiff_120_sec_20261130.yaml",
        "comment": "NN based on SEVIRI FACI matchups"
    },
    "NN_v2": {
        "cfg_file_day": "ch11_satz_max_95_SUNZ_0_80_tdiff_120_sec_20261214.yaml",
        "cfg_file_night": "ch8_satz_max_95_SUNZ_90_180_tdiff_120_sec_20261214.yaml",
        "cfg_file_twilight": "ch11_satz_max_95_SUNZ_80_89_tdiff_120_sec_20261214.yaml",
        "comment": "NN based on SEVIRI FACI matchups. More data, 3.7 <199K not used."
    },
    "NN_v3": {
        "cfg_file_day": "ch14_satz_max_95_SUNZ_0_80_tdiff_120_sec_20261215.yaml",
        "cfg_file_night": "ch8_satz_max_95_SUNZ_90_180_tdiff_120_sec_20261214.yaml",
        "cfg_file_twilight": "ch14_satz_max_95_SUNZ_80_89_tdiff_120_sec_20261215.yaml",
        "comment": "NN based on SEVIRI FACI matchups. More data, 3.7 <199K not used. More channels during day/twilight."
    } 
}

def reorganize_data(cfg, scene, mask):
    """Reorganize data to apply network."""
    n_pixels = np.count_nonzero(mask)
    # Use float32 instead of float64 (cuts RAM in half immediately)
    Xdata = np.empty((n_pixels, len(cfg["channel_list_mband"])), dtype=np.float32)
    # Pre-fetch reference channels once if needed
    ir_105 = scene["ir_105"].values[mask]
    vis_06 = scene["vis_06"].values[mask] 

    for ind, channel in enumerate(cfg["channel_list_mband"]):
        Xdata[:, ind] = scene[channel].values[mask].ravel()
        if channel in ["ir_38", "ir_123"]:
            Xdata[:, ind] -= ir_105
        if channel in ["vis_08", "nir_16"]:
            Xdata[:, ind] = Xdata[:, ind]/vis_06
    return Xdata


def rearrange_ydata(cfg, val):
    """For channel 12 and 3.7 data is trained with differences to 11µm."""
    ind_m15 = cfg["channel_list_mband_out"].index("ir_105")
    for ind, channel in enumerate(cfg["channel_list_mband_out"]):
        if channel in ["ir_38", "ir_123"]:
            val[:, ind, :] += val[:, ind_m15, :]
        if channel in ["vis_08", "nir_16"] and cfg["use_channel_quotas"]:
            ind_m05 = cfg["channel_list_mband_out"].index("vis_06")
            val[:, ind] *=  val[:, ind_m05, :]


def convert_file_to_seviri_with_nn(filename, day_cfg_file, night_cfg_file, twilight_cfg_file, sbaf_version):
    
    # 1. Read the NetCDF file (loads data, coordinates, and all attributes)
    print(filename)
    ds = xr.open_dataset(filename)

    scene = {}
    
    # Inspect global and variable attributes
    print("Global attributes:", ds.attrs)
    print("Variable attributes:", ds["image1"].attrs)
    for dname in ds:
        if "image" in dname or dname=="sunzenith":
            print(dname)
            if ds[dname].attrs["id_tag"] not in PPS_TAGS_TO_FCI_NAME:
                continue
            fci_name = PPS_TAGS_TO_FCI_NAME[ds[dname].attrs["id_tag"]]
            scene[fci_name] = ds[dname]

    convert_to_seviri_with_nn(scene, day_cfg_file, night_cfg_file, twilight_cfg_file, sbaf_version)
    # 2. Modify the data while keeping all attributes intact
    # Using [:] modifies values in-place so variable attributes are NOT stripped
    # ds["temperature"][:] = ds["temperature"] + 273.15
    with xr.set_options(keep_attrs=True):
        # You can now reassign variables directly without using [:]
        for dname in ds:
            if "image" in dname:
                if ds[dname].attrs["id_tag"] in PPS_TAGS_TO_FCI_NAME:
                    fci_name = PPS_TAGS_TO_FCI_NAME[ds[dname].attrs["id_tag"]]    
                    ds[dname] = scene[fci_name]
                if ds[dname].attrs["id_tag"] in ["ch_r04", "ch_r05", "ch_r0914"]:   
                    del ds[dname]

    # 3. Write everything (modified data + all preserved attributes) to a new file
    ds.attrs["history"] += f"\nConverted by sbafs_ann convert_fci using files :\n{day_cfg_file}\n{twilight_cfg_file}\n{night_cfg_file}."
    ds.attrs["platform_name"] = "Meteosat-10from12"
    ds.attrs["sbaf_version"] = sbaf_version 
    ds.attrs["platform"] = "meteosat10from12"
    ds.attrs["sensor"] = "seviri"
    
    outfile = os.path.basename(filename).replace("fci", "seviri").replace("meteosat12", "meteosat10from12")
    out_path = os.path.dirname(filename) 
    ds.to_netcdf(os.path.join(out_path, outfile))
    ds.close()
    
def convert_to_seviri_with_nn(scene, day_cfg_file, night_cfg_file, twilight_cfg_file, sbaf_version ):
    """Apply NN SBAFS to scene."""

    DATADIR = os.path.join(os.path.dirname(__file__), 'data')
    day_cfg_file = os.path.join(DATADIR, os.path.basename(day_cfg_file))
    night_cfg_file = os.path.join(DATADIR, os.path.basename(night_cfg_file))
    twilight_cfg_file = os.path.join(DATADIR, os.path.basename(twilight_cfg_file))
 
    day = scene["sunzenith"].values <= 80
    night = scene["sunzenith"].values >= 88
    twilight = np.logical_and(scene["sunzenith"].values < 88, scene["sunzenith"].values > 80)

    ch_size = scene["ir_105"].values.shape

    day_cfg = read_nn_config(day_cfg_file)
    Xdata = reorganize_data(day_cfg, scene, day)
    day_val = apply_network(day_cfg, Xdata)
    del Xdata
    rearrange_ydata(day_cfg, day_val)
    for ind, channel in enumerate(day_cfg["channel_list_mband_out"]):
        scene[channel].values[day] = day_val[:, ind, 1]
        scene[channel + "_err"] = scene[channel].copy()
        scene[channel + "_err"].attrs.pop("id_tag")
        scene[channel + "_err"].attrs["add_offset"] = 0
        scene[channel + "_err"].values[day] = get_error_estimate(day_val, ind)

    twilight_cfg = read_nn_config(twilight_cfg_file)
    Xdata = reorganize_data(twilight_cfg, scene, twilight)
    twilight_val = apply_network(twilight_cfg, Xdata)
    rearrange_ydata(twilight_cfg, twilight_val)
    # Do twilight before night and so that twilight overlap with night
    for ind, channel in enumerate(twilight_cfg["channel_list_mband_out"]):
        scene[channel].values[twilight] = twilight_val[:, ind, 1]
        scene[channel + "_err"].values[twilight] = get_error_estimate(twilight_val, ind)
            
    night_cfg = read_nn_config(night_cfg_file)
    Xdata = reorganize_data(night_cfg, scene, night)
    night_val = apply_network(night_cfg, Xdata)
    rearrange_ydata(night_cfg, night_val)
    del Xdata
    for ind, channel in enumerate(night_cfg["channel_list_mband_out"]):
        scene[channel].values[night] = night_val[:, ind, 1]
        scene[channel + "_err"].values[night] = get_error_estimate(night_val, ind)
    

    return scene


def process_one_scene(filename, sbaf_version):
    tic = time.time()
    day_cfg_file = NN_SBAF_FCI_TO_METEOSAT10[sbaf_version]["cfg_file_day"]
    night_cfg_file = NN_SBAF_FCI_TO_METEOSAT10[sbaf_version]["cfg_file_night"]
    twilight_cfg_file = NN_SBAF_FCI_TO_METEOSAT10[sbaf_version]["cfg_file_twilight"]
    convert_file_to_seviri_with_nn( filename, day_cfg_file, night_cfg_file, twilight_cfg_file, sbaf_version )
    print(f"Calculated one file in {int(time.time()-tic)} seconds.")
    
if __name__ == '__main__':
    filename = "S_NWC_fci_meteosat12_00000_20260428T1040000Z_20260428T1050000Z.nc"
    day_cfg_file= "ch11_satz_max_95_SUNZ_0_80_tdiff_120_sec_20261130.yaml"
    night_cfg_file= "ch8_satz_max_95_SUNZ_90_180_tdiff_120_sec_20261130.yaml"
    twilight_cfg_file= "ch11_satz_max_95_SUNZ_80_89_tdiff_120_sec_20261130.yaml"
    convert_file_to_seviri_with_nn(filename, day_cfg_file, night_cfg_file, twilight_cfg_file)
