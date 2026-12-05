import os
import json
import torch
from torch.utils.data import Dataset, random_split
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments

# Ví dụ phân loại ý định (intent) của người dùng trong chatbot ăn uống
INTENT_LABELS = {
    "create_menu": 0,      # Lập thực đơn theo ngân sách/mục tiêu
    "adjust_budget": 1,    # Đổi ngân sách / gợi ý món rẻ hơn
    "nutrition_info": 2,   # Hỏi thông tin dinh dưỡng / calo / đạm
    "diet_restriction": 3, # Báo dị ứng / kiêng món / ăn chay
}

class NutriPromptDataset(Dataset):
    def __init__(self, data_path, tokenizer, max_length=128):
        with open(data_path, "r", encoding="utf-8") as f:
            self.data = json.load(f)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        # Mỗi dòng trong data/train_intents.json có dạng:
        # {"text": "Ngân sách 90k/ngày, muốn giảm cân, không ăn hải sản", "intent": "create_menu"}
        encoding = self.tokenizer(
            item["text"],
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        label_id = INTENT_LABELS[item["intent"]]
        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": torch.tensor(label_id, dtype=torch.long),
        }

def main():
    model_name = "vinai/phobert-base"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=len(INTENT_LABELS),
    )

    data_path = os.path.join(os.path.dirname(__file__), "data", "train_intents.json")
    dataset = NutriPromptDataset(data_path, tokenizer)

    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_ds, val_ds = random_split(dataset, [train_size, val_size])

    training_args = TrainingArguments(
        output_dir="./results_nutri",
        num_train_epochs=3,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        learning_rate=2e-5,
        save_strategy="epoch",
        eval_strategy="epoch", # transformers bản mới dùng eval_strategy thay vì evaluation_strategy
        logging_steps=10,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
    )

    trainer.train()
    save_dir = "./models/phobert_nutri_intent"
    model.save_pretrained(save_dir)
    tokenizer.save_pretrained(save_dir)
    print(f"Đã lưu model tại {save_dir}")

if __name__ == "__main__":
    main()