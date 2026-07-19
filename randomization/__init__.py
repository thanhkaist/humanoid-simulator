"""Domain randomization. Phase 4 ships the DRState shape only (inert by
default); Phase 5 wires actual sampling distributions and the push
mechanism."""

from randomization.model_dr import DRState, sample_model_fields

__all__ = ["DRState", "sample_model_fields"]
