from .tcsg import TCSG

__all__ = ["TCSG", "build_model"]


def build_model(args, *, pretrained=True):
    """Use pretrained encoders for training or load a complete TCSG state afterwards."""
    return TCSG(args, pretrained=pretrained)
