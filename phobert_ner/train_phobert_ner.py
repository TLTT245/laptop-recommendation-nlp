from transformers import (
    AutoTokenizer,
    AutoModelForTokenClassification,
    TrainingArguments,
    Trainer
)

from datasets import Dataset
import numpy as np

# ==========================================
# LOAD DATASET
# ==========================================

sentences = []
labels = []

current_tokens = []
current_labels = []

with open(
    "ner_dataset.txt",
    "r",
    encoding="utf-8"
) as f:

    lines = f.readlines()

for line in lines:

    line = line.strip()

    # sentence separator
    if line == "":

        if len(current_tokens) > 0:

            sentences.append(current_tokens)
            labels.append(current_labels)

        current_tokens = []
        current_labels = []

    else:

        token, label = line.split("\t")

        current_tokens.append(token)
        current_labels.append(label)

# ==========================================
# LABEL MAP
# ==========================================

label_list = sorted(
    list(set(
        label
        for sentence in labels
        for label in sentence
    ))
)

label2id = {
    label: i
    for i, label in enumerate(label_list)
}

id2label = {
    i: label
    for label, i in label2id.items()
}

# ==========================================
# PHOBERT TOKENIZER
# ==========================================

model_checkpoint = "vinai/phobert-base"

tokenizer = AutoTokenizer.from_pretrained(
    model_checkpoint,
    use_fast=False
)

# ==========================================
# TOKENIZE FUNCTION
# ==========================================

def tokenize_and_align_labels(examples):

    tokenized_inputs = tokenizer(
        examples["tokens"],
        truncation=True,
        is_split_into_words=True,
        padding=True
    )

    labels = []

    for i in range(len(examples["tokens"])):

        word_labels = examples["ner_tags"][i]

        label_ids = []

        for j, word in enumerate(examples["tokens"][i]):

            if j < len(word_labels):

                label_ids.append(
                    label2id[word_labels[j]]
                )

            else:

                label_ids.append(-100)

        # cắt label nếu quá dài
        label_ids = label_ids[
            :len(tokenized_inputs["input_ids"][i])
        ]

        # padding labels
        label_ids += [-100] * (
            len(tokenized_inputs["input_ids"][i])
            - len(label_ids)
        )

        labels.append(label_ids)

    tokenized_inputs["labels"] = labels

    return tokenized_inputs
# ==========================================
# CREATE HF DATASET
# ==========================================

dataset = Dataset.from_dict({
    "tokens": sentences,
    "ner_tags": labels
})

tokenized_dataset = dataset.map(
    tokenize_and_align_labels,
    batched=True
)

# ==========================================
# LOAD MODEL
# ==========================================

model = AutoModelForTokenClassification.from_pretrained(
    model_checkpoint,
    num_labels=len(label_list),
    id2label=id2label,
    label2id=label2id
)

# ==========================================
# TRAINING ARGUMENTS
# ==========================================

training_args = TrainingArguments(

    output_dir="./phobert_ner_model",

    learning_rate=2e-5,

    per_device_train_batch_size=4,

    num_train_epochs=3,

    weight_decay=0.01,

    logging_steps=10,

    save_strategy="no"
)
# ==========================================
# TRAINER
# ==========================================

trainer = Trainer(

    model=model,

    args=training_args,

    train_dataset=tokenized_dataset
)
# ==========================================
# TRAIN
# ==========================================

trainer.train()

# ==========================================
# SAVE MODEL
# ==========================================

trainer.save_model(
    "./phobert_ner_model"
)

tokenizer.save_pretrained(
    "./phobert_ner_model"
)

print("\nPhoBERT NER model trained successfully!")
# ==========================================
# SAVE FINAL MODEL
# ==========================================

model.save_pretrained(
    "./phobert_ner_model"
)

tokenizer.save_pretrained(
    "./phobert_ner_model"
)

print("\nMODEL SAVED SUCCESSFULLY")