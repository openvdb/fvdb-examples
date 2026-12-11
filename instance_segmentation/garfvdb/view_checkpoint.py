# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0
#
"""View a GARfVDB bundle in the fVDB viewer.

This forwards to ``frgs show`` from fvdb-reality-capture and accepts the same arguments, e.g.
``python view_checkpoint.py safety_park.garfvdb --scale-fraction 0.1 --mask-blend 0.5``.
"""

import tyro
from fvdb_reality_capture.cli.frgs._show import Show


def main() -> None:
    tyro.cli(Show).execute()


if __name__ == "__main__":
    main()
