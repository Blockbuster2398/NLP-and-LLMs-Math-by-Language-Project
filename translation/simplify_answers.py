import json
import os
from pathlib import Path


root_path = Path(__file__).resolve().parent.parent
datasets_path = root_path / "datasets"

new_datasets_path = root_path / "answer_only_datasets"

train_eng = datasets_path / "gsm8k-en" / "train.jsonl"
test_eng = datasets_path / "gsm8k-en" / "test.jsonl"
train_truth = [json.loads(line) for line in open(train_eng, "r", encoding='utf-8') if line.strip()]
test_truth = [json.loads(line) for line in open(test_eng, "r", encoding='utf-8') if line.strip()]
for qa in train_truth:
    qa["answer"] = qa["answer"].split("#")[-1].strip()
for qa in test_truth:
    qa["answer"] = qa["answer"].split("#")[-1].strip()    

for dataset in os.listdir(datasets_path):
    train_path = datasets_path / dataset / "train.jsonl"
    test_path = datasets_path / dataset / "test.jsonl"
    train_data = [json.loads(line) for line in open(train_path, "r", encoding='utf-8') if line.strip()]
    test_data = [json.loads(line) for line in open(test_path, "r", encoding='utf-8') if line.strip()]

    if len(train_data) != len(train_truth):
        raise ValueError(f"{dataset}/train has {len(train_data)} rows; expected {len(train_truth)}")
    if len(test_data) != len(test_truth):
        raise ValueError(f"{dataset}/test has {len(test_data)} rows; expected {len(test_truth)}")

    for row, truth in zip(train_data, train_truth):
        row["answer"] = truth["answer"]
    for row, truth in zip(test_data, test_truth):
        row["answer"] = truth["answer"]
            
    os.makedirs((new_datasets_path / dataset), exist_ok=True)
    with open((new_datasets_path / dataset / "train.jsonl"), "w+") as f:
        for record in train_data:
            f.write(json.dumps(record) + "\n")
    with open((new_datasets_path / dataset / "test.jsonl"), "w+") as f:
            for record in test_data:
                f.write(json.dumps(record) + "\n")
    
    