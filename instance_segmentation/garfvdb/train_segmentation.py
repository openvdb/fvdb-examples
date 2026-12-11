# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0
#
"""Train a GARfVDB instance feature field.

This forwards to ``frgs segment-instances`` from fvdb-reality-capture and accepts the same
arguments. It writes a portable ``.garfvdb`` bundle. See ``python train_segmentation.py --help``.
"""

import tyro
from fvdb_reality_capture.cli.frgs._segment_instances import SegmentInstances


def main() -> None:
    tyro.cli(SegmentInstances).execute()


if __name__ == "__main__":
    main()
