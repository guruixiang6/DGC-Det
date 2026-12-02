"""DGC-Det model extensions for the DEIMv2 runtime."""


def install():
    """Register the complete model and its MPDIoU criterion."""
    from . import mpdiou_criterion  # Criterion registration.
    from .coarse_queries_fine_decoder import install as install_model

    install_model()
