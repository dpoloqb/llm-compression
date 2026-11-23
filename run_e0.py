from compress.model import setup, load_model, to_fp32, count_sizes   # первым: до import torch
from compress.data import load_windows
from compress.evaluate import evaluate

import json
import math
import os
import subprocess
import time
from datetime import datetime

import torch

NAME = "facebook/opt-125m"

started = datetime.now().isoformat(timespec="seconds")
t0 = time.time()

commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
dirty = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, check=True).stdout.strip() != ""

device, env = setup()
model16, tok = load_model(NAME, torch.float16, device)
model32 = to_fp32(model16)
sizes = count_sizes(model16)
assert sizes["S"] == 84_934_656, sizes
w = load_windows(tok)

res16 = evaluate(model16, w["test"])
assert abs(res16["ppl"] - 27.64) <= 0.05, res16["ppl"]

res_stop = evaluate(model32, w["stop"])
res_check = evaluate(model32, w["check"])
res_test = evaluate(model32, w["test"])
L0 = res_stop["L"]
L_limit = {eps: L0 + math.log(1 + eps) for eps in (0.01, 0.05, 0.10)}

record = {
    "stage": "e0",
    "started": started,
    "seconds": round(time.time() - t0, 1),
    "commit": commit,
    "dirty": dirty,
    "env": env,
    "model": NAME,
    "sizes": sizes,
    "fp16_test": res16,
    "stop": res_stop,
    "check": res_check,
    "test": res_test,
    "L_limit": L_limit,
    "ppl32_minus_ppl16_test": res_test["ppl"] - res16["ppl"],
}

os.makedirs("results", exist_ok=True)
with open("results/e0.jsonl", "a") as f:
    f.write(json.dumps(record) + "\n")
print(json.dumps(record, indent=2))