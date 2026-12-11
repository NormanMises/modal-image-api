"""Enabled models. Register a deployment here to expose it through the API."""

from .models.kook_h3_chenxing.deployment import deployment as kook_h3_chenxing
from .models.kook_moss_guanlan.deployment import deployment as kook_moss_guanlan
from .models.minimax_h3_image.deployment import deployment as minimax_h3_image
from .models.white_moss.deployment import deployment as white_moss
from .models.z_image_turbo.deployment import deployment as z_image_turbo

MODEL_DEPLOYMENTS = (z_image_turbo, minimax_h3_image, kook_moss_guanlan, kook_h3_chenxing, white_moss)
