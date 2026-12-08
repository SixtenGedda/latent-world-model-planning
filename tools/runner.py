# Runs inside the Colab kernel and BLOCKS while the queue runs, so the kernel counts as active
# (detached background jobs let the VM be reclaimed after ~1 h of kernel idleness).
import subprocess, time, os
os.makedirs("/content/logs", exist_ok=True)
log = open("/content/logs/all.log", "a")
if not os.path.exists("/content/ckpt/outputs/pusht/checkpoints/model_latest.pth"):
    subprocess.run(["bash", "setup_colab.sh"], cwd="/content/exp", stdout=log, stderr=subprocess.STDOUT)
p = subprocess.Popen(["bash", "run_all.sh"], cwd="/content/exp", stdout=log, stderr=subprocess.STDOUT)
while p.poll() is None:
    time.sleep(60)
    last = open("/content/logs/all.log").read().strip().splitlines()[-1:]
    print(time.strftime("%H:%M:%S"), last, flush=True)
print("RUNNER_EXIT", p.returncode, flush=True)
