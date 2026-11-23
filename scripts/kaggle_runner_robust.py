import os
import sys
import glob
import zipfile
import shutil
import subprocess
import time
from datetime import datetime

PY = sys.executable
WORK = "/tmp/ds"
OUT = "/kaggle/working/results"
ROBUST_SCORES_DIR = "/kaggle/working/results/robust_scores"
os.makedirs(WORK, exist_ok=True)
os.makedirs(OUT, exist_ok=True)
os.makedirs(ROBUST_SCORES_DIR, exist_ok=True)

def log(m):
    s = "[%s] %s" % (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), m)
    print(s, flush=True)
    with open(OUT + "/queue_log.txt", "a") as f:
        f.write(s + "\n")

def find(root, name):
    h = glob.glob(os.path.join(root, "**", name), recursive=True)
    return h[0] if h else None

def run(cmd, cwd=None):
    log("RUN: " + cmd)
    res = subprocess.run(cmd, shell=True, cwd=cwd)
    return res.returncode

log("=== Starting Chunk R (Robustness Benchmark) ===")
run("nvidia-smi -L")
run("pip install -q timm")

# 1. Setup Code
z = find("/kaggle/input", "deepscan_code.zip")
if z:
    zipfile.ZipFile(z).extractall(WORK + "/code")
else:
    train_file = find("/kaggle/input", "train.py")
    if train_file:
        shutil.copytree(os.path.dirname(train_file), WORK + "/code", dirs_exist_ok=True)
    else:
        raise RuntimeError("train.py not found in /kaggle/input")

CODE = os.path.dirname(find(WORK + "/code", "train.py"))
SPLITS = os.path.dirname(find(WORK + "/code", "test.json"))

# Copy robustness.py into CODE/scripts/ if needed
rob_file = find("/kaggle/input", "robustness.py")
if not rob_file:
    rob_file = find(WORK + "/code", "robustness.py")

os.makedirs(os.path.join(CODE, "scripts"), exist_ok=True)
if rob_file and os.path.abspath(rob_file) != os.path.abspath(os.path.join(CODE, "scripts", "robustness.py")):
    shutil.copy(rob_file, os.path.join(CODE, "scripts", "robustness.py"))

ROBUST_SCRIPT = os.path.join(CODE, "scripts", "robustness.py")
if not os.path.exists(ROBUST_SCRIPT):
    raise RuntimeError(f"robustness.py not found at {ROBUST_SCRIPT}")

# 2. Setup Faces Data
FACES = WORK + "/ffpp_faces"
z = find("/kaggle/input", "ffpp_faces.zip")
if z and not os.path.exists(FACES + "/real"):
    log("Extracting ffpp_faces.zip...")
    zipfile.ZipFile(z).extractall(FACES)
elif not os.path.exists(FACES + "/real"):
    real_dirs = glob.glob("/kaggle/input/**/real", recursive=True)
    if real_dirs:
        FACES = os.path.dirname(real_dirs[0])
    else:
        raise RuntimeError("Could not find real face crops in /kaggle/input")

log(f"faces={FACES} code={CODE} splits={SPLITS} script={ROBUST_SCRIPT}")

# 3. Locate Checkpoints
models = ["legacy_xception", "efficientnet_b4"]
checkpoints = {}

for m in models:
    # Look for checkpoint in input dataset
    ckpt_candidates = glob.glob(f"/kaggle/input/**/{m}/**/best_model.pth", recursive=True)
    if not ckpt_candidates:
        ckpt_candidates = glob.glob(f"/kaggle/input/**/{m}_best_model.pth", recursive=True)
    if not ckpt_candidates:
        # Check direct model directory under input
        all_ckpts = glob.glob("/kaggle/input/**/best_model.pth", recursive=True)
        for c in all_ckpts:
            if m in c:
                ckpt_candidates.append(c)
    if not ckpt_candidates:
        raise RuntimeError(f"Checkpoint for {m} not found in /kaggle/input")
    checkpoints[m] = ckpt_candidates[0]
    log(f"Found checkpoint for {m}: {checkpoints[m]}")

# 4. Execute Robustness Benchmark
for m in models:
    ckpt_path = checkpoints[m]
    out_json = os.path.join(OUT, f"robustness_{m}.json")

    if os.path.exists(out_json):
        log(f"SKIP {m} (Already done: {out_json})")
        continue

    cmd = (
        f"{PY} {ROBUST_SCRIPT} --model {m} --checkpoint {ckpt_path} "
        f"--ffpp-dir {FACES} --splits-dir {SPLITS} "
        f"--output-json {out_json} --save-scores-dir {ROBUST_SCORES_DIR} "
        f"--batch-size 32"
    )

    for attempt in range(1, 4):
        log(f"START robustness {m} (attempt {attempt})")
        if run(cmd, cwd=CODE) == 0 and os.path.exists(out_json):
            log(f"SUCCESS robustness {m}")
            break
        log(f"FAILED robustness {m} attempt {attempt}")
        time.sleep(15)
    else:
        log(f"GAVE UP robustness {m}")

with open(os.path.join(OUT, "DONE"), "w") as f:
    f.write("done")

log("=== Chunk R Finished Successfully! ===")
