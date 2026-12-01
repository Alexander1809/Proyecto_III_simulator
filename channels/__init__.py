"""Canales aditivos disponibles."""

from channels.gaussian_channel  import GaussianChannel
from channels.uniform_channel   import UniformChannel
from channels.laplacian_channel import LaplacianChannel

# Fuente única del mapeo nombre → clase (la usan simulación, gráficas y pruebas)
CHANNEL_CLASSES = {
    "Gaussiano" : GaussianChannel,
    "Uniforme"  : UniformChannel,
    "Laplaciano": LaplacianChannel,
}
