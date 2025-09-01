#!/bin/bash

model_path=""
model_alias=""
results_dir=""
dataset_file=""
ip_1=""
port_1=""
ip_2=""
port_2=""
delimiter=""
log_dir="log"

while getopts ":m:a:d:f:i:j:p:q:l:s:" opt; do
    case $opt in
        m)
            model_path=$OPTARG
            ;;
        a)
            model_alias=$OPTARG
            ;;
        d)
            results_dir=$OPTARG
            ;;
        f)
            dataset_file=$OPTARG
            ;;
        i)
            ip_1=$OPTARG
            ;;
        j)
            ip_2=$OPTARG
            ;;
        p)
            port_1=$OPTARG
            ;;
        q)
            port_2=$OPTARG
            ;;
        l)
            log_dir=$OPTARG
            ;;
        s)
            delimiter=$OPTARG
            ;;
        \?)
            echo "Invalid argument: -$OPTARG" >&2
            echo "Usage: $0 -m <model_path> -a <served-model-name> -d <result_output_directory> -f <dataset_file> -i <LLM server ip> -p <LLM server port> [-s <special delimiter in CacheBlend>]"
            exit 1
            ;;
        :)
            echo "Option -$OPTARG needs an argument" >&2
            echo "Usage: $0 -m <model_path> -a <served-model-name> -d <result_output_directory> -f <dataset_file> -i <LLM server ip> -p <LLM server port> [-s <special delimiter in CacheBlend>]"
            exit 1
            ;;
    esac
done

shift $((OPTIND-1))

if [ -d "$results_dir" ]; then
    rm -rf "$results_dir"
fi

mkdir -p "$results_dir"
if [ $? -ne 0 ]; then
    echo "mkdir $results_dir failed"
    exit 1
fi

if [ -d "$log_dir" ]; then
    rm -rf "$log_dir"
fi

mkdir -p "$log_dir"
if [ $? -ne 0 ]; then
    echo "mkdir $log_dir failed"
    exit 1
fi

# ===== 第一个服务，裸推 =====
{
    export OPENAI_API_KEY="EMPTY"
    export OPENAI_API_BASE="http://${ip_1}:${port_1}/v1"

    python_command=(python token_benchmark_ray.py
                    --model "$model_alias"
                    --model-path "$model_path"
                    --mean-output-tokens 100
                    --results-dir "$results_dir"
                    --llm-api openai
                    --dataset-file-name "$dataset_file")

    python warm_up.py --model "$model_alias" --ip "$ip_1" --port "$port_1"
    "${python_command[@]}" --is-raw-reasoning
    
} > "${log_dir}/raw_reasoning.txt" 2>&1 &

pid1=$!

# ===== 第二个服务，使用KVCache =====
{
    export OPENAI_API_KEY="EMPTY"
    export OPENAI_API_BASE="http://${ip_2}:${port_2}/v1"

    python_command=(python token_benchmark_ray.py
                    --model "$model_alias"
                    --model-path "$model_path"
                    --mean-output-tokens 100
                    --results-dir "$results_dir"
                    --llm-api openai
                    --dataset-file-name "$dataset_file")

    [[ -n "$delimiter" ]] && python_command+=(--use-delimiter --delimiter "$delimiter")

    "${python_command[@]}" --is-dump
    "${python_command[@]}"

} > "${log_dir}/use_cache.txt" 2>&1 &

pid2=$!

wait "$pid1"
status1=$?
wait "$pid2"
status2=$?

if (( status1 || status2 )); then
    echo "One or both services failed!"
    exit 1
fi

# 画图的逻辑之后要改，先删掉。
# python plot_doc_qa.py --context-lengths $sizes --result-path $results_dir --model-path $model_path

export OPENAI_API_KEY="EMPTY"
export OPENAI_API_BASE="http://${ip_2}:${port_2}/v1"

python calculate_similarity.py --dataset-file-name $dataset_file --result-path $results_dir --model-path $model_path --model-alias $model_alias
