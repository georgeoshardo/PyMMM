"""PyMMM's napari front ends (the view extra). :mod:`pymmm.gui.extraction` is the
extraction dock: the extraction notebook's steps in napari, ``python -m pymmm.gui``.
:mod:`pymmm.gui.segmentation` is the segmentation dock: the Segmenter on an experiment
group, ``python -m pymmm.gui.segment``.

This package imports nothing itself, so a process-pool worker that imports it (the
spawn start method imports the main module) does not start Qt.
"""
