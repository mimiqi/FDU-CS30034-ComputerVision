#!/usr/bin/env bash
# Run only inside the independently verified xiangfeng allocation.
set -Eeuo pipefail
variant=${1:?variant required}
stop_after=${2:?stopping step required}
job_id=${3:?verified Slurm job required}
node=${4:?verified compute node required}
gpu_uuid=${5:?verified physical GPU UUID required}
case "$variant" in imdn|swinir_light) ;; *) exit 2 ;; esac
[[ "$stop_after" =~ ^[0-9]+$ && "$job_id" =~ ^[0-9]+$ ]] || exit 2
pj_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
workspace=$(cd -- "$pj_dir/../.." && pwd)
python=${REALSR_PYTHON:-/inspurfs/group/mayuexin/chenlx/miniconda3/envs/metrics/bin/python}
experiment=${REALSR_EXPERIMENT:-$workspace/outputs/xiangfeng/realsr_v3_x2_20261202}
data_root=${REALSR_DATA_ROOT:-/storage/group/4dvlab/chenlx/CGproj/data/RealSR_V3_x2}
manifest=$experiment/manifests/realsr_v3_x2_seed42.json
run_dir=$experiment/runs/$variant
umask 0007
export CUDA_VISIBLE_DEVICES="$gpu_uuid" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export XDG_CACHE_HOME="$workspace/.cache/xiangfeng"
export TORCH_HOME="$XDG_CACHE_HOME/torch" MPLCONFIGDIR="$XDG_CACHE_HOME/matplotlib"
export REALSR_VARIANT="$variant" REALSR_STOP_AFTER="$stop_after"
export REALSR_JOB_ID="$job_id" REALSR_NODE="$node" REALSR_STATUS="$experiment/status/$variant.json"
mkdir -p "$experiment/status"
write_status() {
    "$python" -B - "$1" "$2" <<'PY'
import json, os, sys
from datetime import datetime, timezone
from pathlib import Path
p = Path(os.environ['REALSR_STATUS'])
data = {'status':sys.argv[1], 'exit_code':int(sys.argv[2]),
        'variant':os.environ['REALSR_VARIANT'], 'stop_after':int(os.environ['REALSR_STOP_AFTER']),
        'job_id':os.environ['REALSR_JOB_ID'], 'node':os.environ['REALSR_NODE'],
        'gpu_uuid':os.environ['CUDA_VISIBLE_DEVICES'], 'pid':os.getppid(),
        'updated_utc':datetime.now(timezone.utc).isoformat()}
temporary = p.with_suffix('.tmp')
temporary.write_text(json.dumps(data,indent=2)+'\n')
temporary.replace(p)
PY
}
trap 'result=$?; if test "$result" -eq 0; then write_status phase_complete 0; else write_status failed "$result"; fi' EXIT
write_status preflight 0
"$python" -B - <<'PY'
import csv, io, os, pwd, socket, subprocess
from pathlib import Path
assert pwd.getpwuid(os.getuid()).pw_name == 'xiangfeng'
assert socket.gethostname().split('.')[0].replace('-','_') == os.environ['REALSR_NODE'].replace('-','_')
gpu = os.environ['CUDA_VISIBLE_DEVICES']
info = subprocess.check_output(['nvidia-smi','-i',gpu,'--query-gpu=index,uuid,name,memory.free','--format=csv,noheader,nounits'],text=True)
print(info.strip(),flush=True)
row = next(csv.reader(io.StringIO(info)))
assert row[1].strip() == gpu and int(row[3]) >= 12000
processes = subprocess.check_output(['nvidia-smi','-i',gpu,'--query-compute-apps=pid,gpu_uuid','--format=csv,noheader,nounits'],text=True)
for row in csv.reader(io.StringIO(processes)):
    if len(row) != 2 or row[1].strip() != gpu:
        continue
    proc = Path('/proc')/str(int(row[0]))
    owner = pwd.getpwuid(proc.stat().st_uid).pw_name
    exe = os.readlink(proc/'exe').removesuffix(' (deleted)')
    assert owner == 'xiangfeng' and exe in {'/public/home/xiangfeng/GrabGPU/gg','/public/home/xiangfeng/grabgpu/GrabGPU/gg'}, (owner,exe)
print('GPU preflight passed; holder remains running',flush=True)
PY
test -r "$manifest" && test -r "$data_root"
if test "$variant" = imdn; then
    config="$pj_dir/configs/imdn_realsr_x2.json"
    pretrained="$workspace/references/IMDN/checkpoints/IMDN_x2.pth"
else
    config="$pj_dir/configs/swinir_light_realsr_x2.json"
    pretrained="$workspace/outputs/zhongym2024/pretrained/002_lightweightSR_DIV2K_s64w8_SwinIR-S_x2.pth"
fi
mode=(--pretrained "$pretrained")
if test -f "$run_dir/checkpoints/last.pt"; then mode=(--resume); fi
cd "$pj_dir"
write_status running 0
"$python" -B -u -m sr.train --config "$config" --manifest "$manifest" --data-root "$data_root" \
    --variant "$variant" --device cuda --run-dir "$run_dir" --stop-after "$stop_after" "${mode[@]}"
