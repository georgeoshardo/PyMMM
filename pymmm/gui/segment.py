"""``python -m pymmm.gui.segment <experiment.toml or experiment group>``: the
segmentation dock in a new napari viewer.

Light on purpose: segmentation's process-pool workers start by importing this module
(the spawn start method imports the main module), so Qt and napari are imported only
in :func:`main`.
"""

from __future__ import annotations

import argparse
from pathlib import Path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m pymmm.gui.segment",
        description=(
            "Segment an experiment group's trenches with fine-tuned Omnipose "
            "checkpoints in napari: tune the settings on single trenches, then "
            "segment every trench under every checkpoint."
        ),
    )
    parser.add_argument(
        "experiment",
        type=Path,
        nargs="?",
        help="experiment group, or an experiment file (TOML) naming one; or choose one in the dock",
    )
    args = parser.parse_args(argv)

    import napari

    from pymmm.gui.segmentation import SegmentationDock

    viewer = napari.Viewer(title="PyMMM segmentation")
    dock = SegmentationDock(viewer, path=args.experiment)
    viewer.window.add_dock_widget(dock, name="PyMMM segmentation", area="right")
    napari.run()


if __name__ == "__main__":
    main()
