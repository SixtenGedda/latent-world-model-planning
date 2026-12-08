#!/usr/bin/env bash
# One-time setup of a Colab VM for the T12 DINO-WM Push-T experiments.
# Usage (from the project root on your laptop):
#   colab new -s dinowm --gpu T4
#   colab upload -s dinowm exp/setup_colab.sh /content/setup_colab.sh
#   echo '!bash /content/setup_colab.sh > /content/setup.log 2>&1' | colab exec -s dinowm
set -euo pipefail

DINO_WM_COMMIT=0a9492fa12044b852ae9e001cc74604b79c8bb0c
OSF_VIEW=a56a296ce3b24cceaf408383a175ce28

cd /content
if [ ! -d dino_wm ]; then
  git clone -q https://github.com/gaoyuezhou/dino_wm.git
fi
git -C dino_wm checkout -q "$DINO_WM_COMMIT"

# PointMaze needs mujoco-py/d4rl; we only use Push-T, so make that import optional.
python - <<'EOF'
p = "/content/dino_wm/env/__init__.py"
s = open(p).read()
old = "from .pointmaze import U_MAZE\n"
if "U_MAZE = None" not in s:
    s = s.replace(old, "try:\n    from .pointmaze import U_MAZE\nexcept Exception:\n    U_MAZE = None\n")
    open(p, "w").write(s)
EOF

pip install -q gym==0.23.1 "pymunk<7" shapely scikit-image pygame hydra-core omegaconf \
  einops decord wandb submitit imageio imageio-ffmpeg cloudpickle

mkdir -p /content/ckpt /content/data
if [ ! -f /content/ckpt/outputs/pusht/checkpoints/model_latest.pth ]; then
  wget -q -O /content/ckpt/outputs.zip "https://osf.io/download/xvzs4/?view_only=${OSF_VIEW}"
  (cd /content/ckpt && unzip -q outputs.zip && rm outputs.zip)
fi
if [ ! -d /content/data/pusht_noise ]; then
  wget -q -O /content/data/pusht_noise.zip "https://osf.io/download/k2d8w/?view_only=${OSF_VIEW}"
  (cd /content/data && unzip -q pusht_noise.zip && rm pusht_noise.zip)
fi
echo SETUP_DONE
