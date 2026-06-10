#!/usr/bin/env bash
# 2-GPU 병렬 재캡션 실행. 각 GPU에 별도 vLLM 인스턴스 (data parallel).
#
# 사용법:
#   ./run_recaption.sh                 # 전체 데이터셋
#   ./run_recaption.sh pascal50s nocaps  # 특정 데이터셋만 (smoke test)
set -u
cd "$(dirname "$0")"

PY=${PY:-python}           # vllm 설치된 env의 python
DATASETS="${*:-}"          # 빈 문자열이면 전체 (recaption.py 기본값)

# vLLM 0.19.1 V1 engine IPC handshake가 parent↔EngineCore 사이에서 데드락.
# MP 끄면 같은 프로세스에서 inline 실행 → 정상 동작.
export VLLM_ENABLE_V1_MULTIPROCESSING=0

mkdir -p logs

BATCH=${BATCH:-16}

CUDA_VISIBLE_DEVICES=0 nohup $PY recaption.py --rank 0 --world-size 2 --batch-size $BATCH \
    ${DATASETS:+--datasets $DATASETS} > logs/rank0.log 2>&1 &
R0=$!
CUDA_VISIBLE_DEVICES=1 nohup $PY recaption.py --rank 1 --world-size 2 --batch-size $BATCH \
    ${DATASETS:+--datasets $DATASETS} > logs/rank1.log 2>&1 &
R1=$!

echo "launched rank0(pid $R0) + rank1(pid $R1)"
echo "logs: $(pwd)/logs/rank{0,1}.log"
echo "tail -f logs/rank0.log  # monitor"
