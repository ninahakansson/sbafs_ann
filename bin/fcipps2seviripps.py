#!/usr/bin/env python
# -*- coding: utf-8 -*-
# Copyright (c) 2019 level1c4pps developers
#
# This file is part of level1c4pps
#
# level1c4pps is free software: you can redistribute it and/or modify it
# under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# level1c4pps is distributed in the hope that it will be useful, but
# WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
# General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with level1c4pps.  If not, see <http://www.gnu.org/licenses/>.

"""Script to convert FCI level-1 to PPS level-1c format using Pytroll/Satpy."""

import argparse
from sbafs_ann.convert_fci import process_one_scene


if __name__ == "__main__":
    """ Create PPS-format level1c data
    From a list of MERSI-2 level-1 files create a NWCSAF/PPS formatet level1c file for pps.
    """
    parser = argparse.ArgumentParser(
        description=('Script to produce a PPS-level1c file for a FCI level-1 scene'))
    parser.add_argument('l1cfile', metavar='fileN', type=str, nargs=1,
                        help='PPS FCI lvl1c file')
    parser.add_argument('--as_seviri', type=str,
                        required=True, default='NN_v1',
                        help="Channel correction method to use")

    options = parser.parse_args()
    process_one_scene(options.l1cfile[0], options.as_seviri)
