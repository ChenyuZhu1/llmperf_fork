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

from collections import Counter
import re
import string
import jieba
import argparse
from json_repair import json_repair

from transformers import AutoTokenizer, LlamaTokenizerFast

import configparser

CONFIG_FILE = pathlib.Path(__file__).with_name("config.ini")

config = configparser.ConfigParser()
config.read(CONFIG_FILE, encoding="utf-8")

MAX_NUM_OF_REQUESTS_PER_INPUT_LENGTH: int = config.getint("limits", "max_num_of_requests_per_input_length", fallback=1)

RESULTS_VERSION = "2023-08-31"

stopwords_path = pathlib.Path(__file__).parent.joinpath("stopwords.txt")
STOPWORDS: list[str] = [i.strip() for i in stopwords_path.open('r', encoding='utf-8').readlines()]

DOC_QA_PROMPT_PREFIX = "You will be asked a question after reading several passages. Please directly answer the question based on the given passages. DO NOT repeat the question. The answer should be within 10 words.\n The passages are:"
DOC_QA_QUERY_PROMPT = "Please answer the question directly based on the given passages. DO NOT repeat the question. The answer should be within 10 words. \n The question is: "


class LLMPerfResults:
    def __init__(
        self,
        name: str,
        metadata: Dict[str, Any] = None,
    ):
        self.name = name
        self.metadata = metadata or {}
        self.timestamp = int(time.time())
        self.metadata["timestamp"] = self.timestamp
        self.version = RESULTS_VERSION

    def to_dict(self):
        data = {
            "version": self.version,
            "name": self.name,
        }
        data.update(self.metadata)
        data = flatten_dict(data)
        return data

    def json(self):
        data = self.to_dict()
        return json.dumps(data)


def upload_to_s3(results_path: str, s3_path: str) -> None:
    """Upload the results to s3.

    Args:
        results_path: The path to the results file.
        s3_path: The s3 path to upload the results to.

    """

    command = ["aws", "s3", "sync", results_path, f"{s3_path}/"]
    result = subprocess.run(command)
    if result.returncode == 0:
        print("Files uploaded successfully!")
    else:
        print("An error occurred:")
        print(result.stderr)


def sample_random_positive_int(mean: int, stddev: int) -> int:
    """Sample random numbers from a gaussian distribution until a positive number is sampled.

    Args:
        mean: The mean of the gaussian distribution to sample from.
        stddev: The standard deviation of the gaussian distribution to sample from.

    Returns:
        A random positive integer sampled from the gaussian distribution.
    """
    ret = -1
    while ret <= 0:
        ret = int(random.gauss(mean, stddev))
    return ret


def flatten_dict(d, parent_key="", sep="_"):
    items = []
    for k, v in d.items():
        new_key = f"{parent_key}{sep}{k}" if parent_key else k
        if isinstance(v, dict):
            items.extend(flatten_dict(v, new_key, sep=sep).items())
        else:
            items.append((new_key, v))
    return dict(items)


def split_passages(context: str):
    import re
    passages = re.split(r"(Passage \d+:\n)", context)
    passages = [p for p in passages if p.strip()]
    all_passages = []
    for i in range(len(passages)):
        if i % 2 == 0:
            all_passages.append(passages[i] + passages[i + 1])
    return all_passages


def context_string_to_token_id_list(context: str, delimiter: str, use_delimiter: bool, tokenizer):
    if not use_delimiter:
        return tokenizer.encode(context)[1:]
    all_passages = split_passages(context)
    random.shuffle(all_passages)
    result = tokenizer.encode(delimiter)[1:]
    for passage in all_passages:
        result += tokenizer.encode(passage)[1:]
        result += tokenizer.encode(delimiter)[1:]
    return result


def get_prompts_for_dumping(
    dataset_file_name,
    tokenizer,
    mean_output_tokens=500,
    stddev_output_tokens=100,
    delimiter=" # # ",
    use_delimiter=False,
):
    prompts = []
    num_output_tokens_list = []
    ground_truths_list = []
    questions_list = []

    all_chunk_string_list = []
    num_of_requests = 0

    local_prompts_file_path = pathlib.Path(__file__).parent.resolve() / (dataset_file_name + ".jsonl")
    with open(local_prompts_file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    data = json.loads(line)
                    if data["context"].startswith("Passage "):
                        all_passages = split_passages(context=data["context"])
                        all_chunk_string_list += all_passages
                        num_of_requests += 1
                        if num_of_requests >= MAX_NUM_OF_REQUESTS_PER_INPUT_LENGTH:
                            break
                except json.JsonDecodeError as e:
                    print(f"Error decoding JSON: {e}")


    prompt_prefix_token_ids = tokenizer.encode(DOC_QA_PROMPT_PREFIX)[1:]
    special_str_token_ids = tokenizer.encode(delimiter)[1:]

    prompts.append((special_str_token_ids + prompt_prefix_token_ids + special_str_token_ids, len(special_str_token_ids + prompt_prefix_token_ids + special_str_token_ids)))
    num_output_tokens_list.append(1)
    ground_truths_list.append("")
    questions_list.append("")

    for chunk_string in all_chunk_string_list:
        chunk_token_ids = special_str_token_ids + tokenizer.encode(chunk_string)[1:] + special_str_token_ids
        prompts.append((chunk_token_ids, len(chunk_token_ids)))
        num_output_tokens_list.append(1)
        ground_truths_list.append("")
        questions_list.append("")

    return prompts, num_output_tokens_list, ground_truths_list, questions_list


def get_prompts_from_dataset_files(
    dataset_file_name,
    tokenizer,
    mean_output_tokens=500,
    stddev_output_tokens=100,
    delimiter=" # # ",
    use_delimiter=False,
):
    get_token_ids_list = lambda text: tokenizer.encode(text)
    prompts = []
    num_output_tokens_list = []
    ground_truths_list = []
    questions_list = []
    local_prompts_file_path = pathlib.Path(__file__).parent.resolve() / (dataset_file_name + ".jsonl")
    with open(local_prompts_file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    data = json.loads(line)
                    if not use_delimiter or data["context"].startswith("Passage "):
                        prompt_prefix_token_ids = tokenizer.encode(delimiter)[1:] + tokenizer.encode(DOC_QA_PROMPT_PREFIX)[1:]
                        context_token_ids = context_string_to_token_id_list(context=data["context"], delimiter=delimiter, use_delimiter=use_delimiter, tokenizer=tokenizer)
                        # suffix_token_ids = get_token_ids_list("[INST] " + DOC_QA_QUERY_PROMPT + data["input"] + "[/INST]")
                        suffix_token_ids = get_token_ids_list(DOC_QA_QUERY_PROMPT + data["input"])
                        prompt_token_ids = prompt_prefix_token_ids + context_token_ids + suffix_token_ids
                        prompts.append((prompt_token_ids, len(prompt_token_ids)))
                        num_output_tokens_list.append(
                            sample_random_positive_int(
                                mean_output_tokens, stddev_output_tokens
                            )
                        )
                        ground_truths_list.append(data["answers"][0])
                        questions_list.append(data["input"])
                        if len(prompts) >= MAX_NUM_OF_REQUESTS_PER_INPUT_LENGTH:
                            break
                    else:
                        continue
                except json.JsonDecodeError as e:
                    print(f"Error decoding JSON: {e}")

    return prompts, num_output_tokens_list, ground_truths_list, questions_list

def normalize_text(text: str) -> str:
    pattern = r'[\u3000-\u303F\uFF00-\uFFEF' + re.escape(string.punctuation) + ']'
    text = re.sub(pattern, '', text)
    text = re.sub(r"\b(a|an|the)\b", '', text)
    words = jieba.lcut(text)
    words = [word.strip().lower() for word in words]
    filtered_words = [word for word in words if word not in STOPWORDS and word != ""]
    text = ' '.join(map(str, filtered_words))
    return text

# def normalize_text(text: str) -> str:

#     def remove_articles(text):
#         return re.sub(r"\b(a|an|the)\b", " ", text)
    
#     def white_space_fix(text):
#         return " ".join(text.split())
    
#     def remove_punc(text):
#         exclude = set(string.punctuation)
#         return "".join(ch for ch in text if ch not in exclude)
    
#     def lower(text):
#         return text.lower()
    
#     return white_space_fix(remove_articles(remove_punc(lower(text))))

def f1_scores(llm_outputs: list[str], ground_truths: list[str]) -> list[float]:
    results = []
    for llm_output, ground_truth in zip(llm_outputs, ground_truths):
        llm_output_tokens = normalize_text(llm_output).split()
        ground_truth_tokens = normalize_text(ground_truth).split()
        common = Counter(llm_output_tokens) & Counter(ground_truth_tokens)
        num_same = sum(common.values())
        if num_same == 0:
            results.append(0)
        else:
            precision = 1.0 * num_same / len(llm_output_tokens)
            recall = 1.0 * num_same / len(ground_truth_tokens)
            results.append((2 * precision * recall) / (precision + recall))
    return results

def get_f1_score(llm_outputs: list[str], ground_truths: list[str]):
    all_f1_score = f1_scores(llm_outputs, ground_truths)
    return sum(all_f1_score) / len(all_f1_score)

def get_semantic_similarity(
    questions: list[str], ground_truths: list[str], llm_outputs: list[str], model_alias: str
):
    address = os.environ.get("OPENAI_API_BASE")
    if not address:
        raise ValueError("the environment variable OPENAI_API_BASE must be set.")
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        raise ValueError("the environment variable OPENAI_API_KEY must be set.")
    headers = {"Authorization": f"Bearer {key}"}
    if not address:
        raise ValueError("No host provided.")
    if not address.endswith("/"):
        address = address + "/"
    address += "chat/completions"

    all_similarities = []

    for question, ground_truth, llm_output in zip(questions, ground_truths, llm_outputs):
        content = ("Now you need to evaluate the degree of relevance of the <predicted_answer> and the <annotated_answer> to the <question>, and then give an integer between 0 and 100. 0 implies that <predicted_answer> is completely unrelated to <annotated_answer>, and 100 implies that these two are completely related. \n"
                    "Please give your output in JSON format. Only include 'score' as the key, together with an integer between 0 and 100. Please give your output in the format {'score': xxx}, and DON'T give any other information. \n"
                    f"The question is: {{{question}}}, <annotated_answer> is: {{{ground_truth}}}, and <predicted_answer> is: {{{llm_output}}}")
        messages = [{"role": "user", "content": content}]
        data = {"model": model_alias, "messages": messages}
        response = requests.post(address, json=data, headers=headers)
        response.raise_for_status()
        content_str = response.json()["choices"][0]["message"]["content"]
        try:
            content_str = content_str.strip()
            content_str = content_str[content_str.find("{") : content_str.rfind("}") + 1]
            output_dict: dict = json_repair.loads(content_str)
            similarity_score = output_dict["score"]
            all_similarities.append(similarity_score)
        except Exception as e:
            print(f"content_str: {content_str}")
            print(f"Error happened: {e}")
    print(f"length of all similarities: {len(all_similarities)}")
    if len(all_similarities) == 0:
        return 0
    return sum(all_similarities) / len(all_similarities)
