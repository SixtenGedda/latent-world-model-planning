# Prints the software environment of the Colab VM (run with `colab exec -f tools/envinfo.py`).
import platform, subprocess, sys
import torch

sh = lambda c: subprocess.run(c, shell=True, capture_output=True, text=True).stdout.strip()
print("python", sys.version.split()[0])
print("platform", platform.platform())
print("torch", torch.__version__, "| cuda", torch.version.cuda, "| cudnn", torch.backends.cudnn.version())
print("gpu", sh("nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader"))
print("dino_wm commit", sh("git -C /content/dino_wm rev-parse HEAD"))
keep = ("torch", "torchvision", "numpy", "scipy", "gym", "pymunk", "shapely", "scikit-image", "pygame", "hydra-core",
        "omegaconf", "einops", "decord", "imageio", "imageio-ffmpeg", "cloudpickle", "opencv-python", "pillow", "xformers")
for line in sh(f"{sys.executable} -m pip freeze").splitlines():
    if line.split("==")[0].split(" @")[0].lower() in keep:
        print(line)
