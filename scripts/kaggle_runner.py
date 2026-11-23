import os, sys, glob, zipfile, shutil, subprocess, time
from datetime import datetime

CHUNK = "X"
PY = sys.executable
WORK, OUT, CK = "/tmp/ds", "/kaggle/working/results", "/tmp/ckpt"
os.makedirs(WORK, exist_ok=True); os.makedirs(OUT, exist_ok=True)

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
    return subprocess.run(cmd, shell=True, cwd=cwd).returncode

log("chunk %s start" % CHUNK)
run("nvidia-smi -L")
run("pip install -q timm")

# Setup Code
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
EVAL = find(WORK + "/code", "eval_cross.py")
SPLITS = os.path.dirname(find(WORK + "/code", "train.json"))

# Setup Faces Data
FACES = WORK + "/ffpp_faces"
z = find("/kaggle/input", "ffpp_faces.zip")
if z:
    log("Extracting ffpp_faces.zip...")
    zipfile.ZipFile(z).extractall(FACES)
else:
    real_dirs = glob.glob("/kaggle/input/**/real", recursive=True)
    if real_dirs:
        FACES = os.path.dirname(real_dirs[0])
    else:
        raise RuntimeError("Could not find real face crops in /kaggle/input")

log("faces=%s code=%s splits=%s" % (FACES, CODE, SPLITS))

def fold_jobs(fold, models):
    jobs = []
    d = "%s/holdout_%s" % (CK, fold)
    for m in models:
        res = "%s/eval_%s_holdout_%s.json" % (OUT, m, fold)
        tr = ("%s train.py --model %s --hold-out-method %s --data-dir %s --save-dir %s "
              "--splits-dir %s --epochs 5 --batch-size 32 --resume") % (PY, m, fold, FACES, d, SPLITS)
        ev = ("%s %s --model %s --hold-out-method %s --checkpoint %s/%s/best_model.pth "
              "--ffpp-dir %s --splits-dir %s --output-json %s --save-scores %s/scores_%s_holdout_%s.csv "
              "--batch-size 32") % (PY, EVAL, m, fold, d, m, FACES, SPLITS, res, OUT, m, fold)
        jobs.append(("%s %s train" % (fold, m), tr, None))
        jobs.append(("%s %s eval" % (fold, m), ev, res))
    return jobs

BOTH = ["legacy_xception", "efficientnet_b4"]
if CHUNK == "S":
    jobs = [("smoke", "%s train.py --model legacy_xception --data-dir %s --save-dir %s/smoke --splits-dir %s "
             "--epochs 1 --batch-size 16 --max-samples 64" % (PY, FACES, CK, SPLITS), None)]
elif CHUNK == "A":
    jobs = fold_jobs("NeuralTextures", ["efficientnet_b4"]) + fold_jobs("Deepfakes", BOTH)
elif CHUNK == "B":
    jobs = fold_jobs("FaceSwap", BOTH)
else:
    jobs = fold_jobs("Face2Face", BOTH)

for name, cmd, res in jobs:
    if res and os.path.exists(res):
        log("SKIP " + name); continue
    for attempt in range(1, 4):
        log("START %s (attempt %d)" % (name, attempt))
        if run(cmd, cwd=CODE) == 0:
            log("SUCCESS " + name); break
        log("FAILED %s attempt %d" % (name, attempt)); time.sleep(15)
    else:
        log("GAVE UP " + name)
open(OUT + "/DONE", "w").write("done")
log("chunk %s finished" % CHUNK)