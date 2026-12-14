"""The one special error of the cell."""


class TryAgain(RuntimeError):
    """This try at a screw failed in a harmless way (screw not found, lost from sight, not centred): go back to hover
    and try again. Every other RuntimeError is a real fault (arm, camera, network, vision process) and stops the run."""
