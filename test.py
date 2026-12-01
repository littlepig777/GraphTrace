from vllm import LLM, SamplingParams
import pandas as pd
from tqdm import tqdm
import textwrap
from transformers import AutoTokenizer
import os
import argparse
import time
import re

# os.environ["CUDA_VISIBLE_DEVICES"] = "1"

parser = argparse.ArgumentParser(description="")

parser.add_argument('-d', "--device_nums", type=int, default=8, help="The cuda available")
parser.add_argument('-s', "--seed", type=int, default=42, help="The random seed")
parser.add_argument('-b', "--batch_size", type=int, default=500, help="batch size of inference")
parser.add_argument('-wo', "--without_think", action='store_true', help="cancel thinking in inference")

args = parser.parse_args()
device_nums = args.device_nums
seed = args.seed
batch_size = args.batch_size
without_think = args.without_think

model_path = ''
tokenizer = AutoTokenizer.from_pretrained(model_path)
llm = LLM(model=model_path, tensor_parallel_size=device_nums, seed=seed)
sampling_params = SamplingParams(temperature=0.6, top_k=50, max_tokens=10000, seed=seed, )

gofa_test_data_path = r''
df = pd.read_csv(gofa_test_data_path)

save_path = f''

# 准确率结果的保存路径
metrics_save_path = f''

try:
    reasonings = []
    answers = []
    responses = []
    messages = []
    start_time = time.time()
    for index, row in tqdm(df.iterrows(), total=len(df), desc=f"load test data"):
        prompt = row['prompt']
        messages.append([{"role": "user", "content": prompt}])

    inputs = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=False,
        return_tensors=None
    )
    df['input'] = inputs
    for i in tqdm(range(0, len(inputs), batch_size), desc=f'Inference on test data'):
        if i + batch_size > len(inputs):
            inputs_batch = inputs[i:]
        else:
            inputs_batch = inputs[i:i + batch_size]
        outputs = llm.generate(inputs_batch, sampling_params)
        for output in outputs:
            response = output.outputs[0].text

            try:
                if without_think:
                    reasoning = ''
                    answer = response.strip()
                else:
                    # reasoning_part, answer_part = response.split('<think>')[-1].split('</think>')
                    reasoning_part, _, answer_part = re.split(r'(</think>)', response, maxsplit=1)
                    reasoning = reasoning_part.strip()
                    answer = answer_part.strip()
            except Exception as e:
                print(f"Error decoding response for row {i}: {e}")
                reasoning = "Error in reasoning extraction"
                answer = "Error in answer extraction"
            responses.append(response)
            reasonings.append(reasoning)
            answers.append(answer)

    end_time = time.time()
    inference_time = end_time - start_time
    df['answer'] = answers
    df['reasoning'] = reasonings
    df['response'] = responses

    labels = [0] * len(df)
    for index, row in tqdm(df.iterrows(), total=len(df), desc="get label", leave=False):
        ground_truth = row['ground_truth']
        answer = row['answer']
        task = row['task']
        try:
            pattern = r'Answer:[^\d\-+]*([-+]?\d+(?:\.\d{1,2})?)' if task == 'gr' else r'Answer:\s*(.*?)\s*Brief_reasoning:'
            match = re.search(pattern, answer, re.IGNORECASE | re.DOTALL)
            ans = match.group(1).strip()
            if task == 'gr':
                labels[index] = abs(float(ans) - float(ground_truth))
            elif str(ans).lower().strip() == str(ground_truth).lower().strip():
                # if ans == ground_truth:
                labels[index] = 1
        except Exception as e:
            print(f"Error resolution response for row {index}: {e}")
            ans = answer
            df.at[index, 'answer'] = 'Error in final answer extraction'

    df['label'] = labels

    # 保存结果
    dir_path = os.path.dirname(save_path)
    if not os.path.exists(dir_path):
        os.makedirs(dir_path, exist_ok=True)
    df.to_csv(save_path, index=False)

except FileNotFoundError:
    print(f"[ERROR] File not found: {gofa_test_data_path}")

except Exception as e:
    print(f"[ERROR] Failed to process {gofa_test_data_path}: {str(e)}")


# 计算准确率
def calculate_ratio(group, column_name, statis_value, metric):
    total_samples = len(group)
    if metric == 'mae':
        target_predictions = (group[column_name]).sum()
    else:
        target_predictions = (group[column_name] == statis_value).sum()
    target_ratio = target_predictions / total_samples if total_samples > 0 else 0
    return target_ratio


def calculate_metrics(group, metrics=None, metrics_name=None):
    results = {}
    if metrics_name is None:
        metrics_name = ['accuracy', 'response_type_error', 'answer_type_error']
    for name in metrics_name:
        results[name] = None
    if metrics is None:
        if set(group['task']) == {'gr'}:
            metrics = {'mae': ['label', None], 'response_type_error': ['answer', 'Error in answer extraction'],
                       'answer_type_error': ['answer', 'Error in final answer extraction']}
        else:
            metrics = {'accuracy': ['label', 1], 'response_type_error': ['answer', 'Error in answer extraction'],
                       'answer_type_error': ['answer', 'Error in final answer extraction']}
    for metric, (column_name, statis_value) in metrics.items():
        results[metric] = calculate_ratio(group, column_name, statis_value, metric)

    return pd.Series(results)


if 'gr' in set(df['task']):
    metrics_name = ['mae', 'accuracy', 'response_type_error', 'answer_type_error']
else:
    metrics_name = None
metrics_df = df.groupby(['dataset', 'task']).apply(calculate_metrics, metrics_name=metrics_name).reset_index()
metrics_df['inference_time'] = inference_time / len(df) if len(df) > 0 else 0
print(metrics_df)
metrics_dir_path = os.path.dirname(metrics_save_path)
if not os.path.exists(metrics_dir_path):
    os.makedirs(metrics_dir_path, exist_ok=True)
metrics_df.to_csv(metrics_save_path, index=False)

