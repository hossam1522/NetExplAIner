#!/usr/bin/env bash
# usage: start_judge.sh <port> <gpus> [num_parallel]   judge ollama 0.40.6 (gemma3:27b)
port=$1; gpus=$2; par=${3:-2}
export OLLAMA_MODELS=$HOME/NetExplAIner_exp/ollama_models_new OLLAMA_HOST=127.0.0.1:$port CUDA_VISIBLE_DEVICES=$gpus OLLAMA_NUM_PARALLEL=$par OLLAMA_KEEP_ALIVE=24h OLLAMA_MAX_LOADED_MODELS=1
exec setsid nohup $HOME/NetExplAIner_exp/ollama_new/bin/ollama serve > $HOME/NetExplAIner_exp/logs/ollama_judge_$port.log 2>&1 &
