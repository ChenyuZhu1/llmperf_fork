import json
import math
import pathlib
import random
import subprocess
import time
from datetime import datetime
from typing import Any, Dict, Tuple
import os
import requests

from llmperf.utils import get_semantic_similarity

import argparse

def get_raw_reasoning_outputs(dataset_file_name: str, result_path: str, model_path: str) -> list[str]:
    raw_reasoning_outputs = []
    questions = []
    model_name = os.path.basename(model_path)
    # for context_length in context_lengths:
    filename = f"{result_path}/docqa_outputs_{dataset_file_name}_{model_name}_raw_reasoning.jsonl"
    with open(filename, "r") as file:
        for line in file:
            data = json.loads(line)
            raw_reasoning_outputs.append(data[0]["output"])
            questions.append(data[0]["question"])
    return raw_reasoning_outputs, questions


def get_use_cache_outputs(dataset_file_name: str, result_path: str, model_path: str) -> list[str]:
    use_cache_outputs = []
    model_name = os.path.basename(model_path)
    # for context_length in context_lengths:
    filename = f"{result_path}/docqa_outputs_{dataset_file_name}_{model_name}_use_cache.jsonl"
    with open(filename, "r") as file:
        for line in file:
            data = json.loads(line)
            use_cache_outputs.append(data[0]["output"])
    return use_cache_outputs


def run(dataset_file_name: str, result_path: str, model_path: str, model_alias: str):
    raw_reasoning_outputs, questions = get_raw_reasoning_outputs(dataset_file_name, result_path, model_path)
    use_cache_outputs = get_use_cache_outputs(dataset_file_name, result_path, model_path)
    semantic_similarity = get_semantic_similarity(questions=questions, ground_truths=raw_reasoning_outputs, llm_outputs=use_cache_outputs, model_alias=model_alias)
    print(f"overall semantic similarity between raw reasoning and using KVCache: {semantic_similarity}")

args = argparse.ArgumentParser()

args.add_argument(
    "--dataset-file-name",
    type=str,
    required=True,
    help="All context lengths to measure similarity. Use commas to separate them. ",
)

args.add_argument("--result-path", type=str, required=True, help="Result path")

args.add_argument("--model-path", type=str, required=True, help="Model source file path")
args.add_argument("--model-alias", type=str, required=True, help="Model alias while launching the LLM server")

if __name__ == "__main__":
    args = args.parse_args()
    # context_lengths = args.context_lengths.split(",")
    
    run(dataset_file_name = args.dataset_file_name, result_path=args.result_path, model_path=args.model_path, model_alias=args.model_alias)