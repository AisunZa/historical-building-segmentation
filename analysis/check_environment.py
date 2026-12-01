"""Report installed versions without importing heavy packages or changing the environment."""
import sys
from importlib.metadata import version, PackageNotFoundError

print("Python:", sys.version.split()[0])
for name in ("numpy", "pandas", "opencv-python", "opencv-python-headless", "geopandas", "rasterio", "scipy", "torch", "torchvision", "segmentation-models-pytorch", "tqdm", "pyproj"):
    try:
        print(f"{name}=={version(name)}")
    except PackageNotFoundError:
        print(f"{name}: not found in package metadata")
