#!/bin/bash
# Run from repo root, under the heavy lock. Starts the Qwen teacher on one card, collects, stops the teacher.
set -uo pipefail
O=plan/hy4-m2-m3/out/m3-smoke; PY=trainer/.venv/bin/python; M=/run/media/adam-zhang/SERVE/models/hf/Qwen/Qwen2.5-0.5B-Instruct
export HIP_VISIBLE_DEVICES=2 HF_HOME=$PWD/trainer/.cache/hf
$PY -c "import torch;p=torch.cuda.get_device_properties(0);print('device',p.name,getattr(p,'pci_bus_id','?'))"
$PY $O/scripts/teacher_server.py $M 18431 32 > $O/logs/teacher.log 2>&1 &
SRV=$!
for i in $(seq 120); do grep -q ready $O/logs/teacher.log && break; sleep 1; done
$PY -m loop_data collect --pool $O/data/pool.jsonl --output $O/data/${OUT:-collected}.jsonl --journal $O/data/${OUT:-collected}.journal \
  --model qwen2.5-0.5b-instruct --teacher "Qwen2.5-0.5B-Instruct@7ae5576 HF-transformers bf16 m3-smoke" --profile qwen \
  --tokenizer-dir $M --base-url http://127.0.0.1:18431/v1 --clients 32 --max-tokens "$1" --max-new "$2" --split train "${@:3}"
RC=$?
kill -TERM $SRV; wait $SRV
echo collect_rc=$RC
