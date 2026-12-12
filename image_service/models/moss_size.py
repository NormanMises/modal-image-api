from .moss_config import LONG_EDGE


def generation_size(width: int, height: int) -> tuple[int, int]:
    long_side = max(width, height)
    short_side = min(width, height)
    # EmptyFlux2LatentImage uses one latent cell per 16 pixels.
    cells = (short_side * (LONG_EDGE // 16) + long_side // 2) // long_side
    short_edge = max(1, cells) * 16
    return (LONG_EDGE, short_edge) if width >= height else (short_edge, LONG_EDGE)
