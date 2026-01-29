import pandas as pd
from sklearn.metrics import f1_score
from transformers import AutoTokenizer, AutoModel
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.multiclass import OneVsRestClassifier
from sklearn.svm import SVC
from torch.utils.data import Dataset, DataLoader
import torch
import torch.nn as nn
import numpy as np
import ast
import os

# Load datasets
train_data = pd.read_csv(r"C:\Users\Kalyani\Downloads\unfair_tos_train (1).csv")
val_data = pd.read_csv(r"C:\Users\Kalyani\Downloads\unfair_tos_validation.csv")
test_data = pd.read_csv(r"C:\Users\Kalyani\Downloads\unfair_tos_test.csv")

# Convert string to list of ints
def safe_literal_eval(label_str):
    try:
        label_list = ast.literal_eval(label_str)
        return [int(x) for x in label_list]
    except (ValueError, SyntaxError):
        return []

train_data['labels'] = train_data['labels'].apply(safe_literal_eval)
val_data['labels'] = val_data['labels'].apply(safe_literal_eval)
test_data['labels'] = test_data['labels'].apply(safe_literal_eval)

# Unique labels
all_labels = [label for sublist in train_data['labels'] for label in sublist]
unique_labels = sorted(list(set(all_labels)))
if not unique_labels:
    unique_labels = [0]

# Split data into input texts and labels
train_texts = train_data['text']
train_labels = train_data['labels']

val_texts = val_data['text']
val_labels = val_data['labels']

test_texts = test_data['text']
test_labels = test_data['labels']

# Dataset
class LegalDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, unique_labels):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.unique_labels = unique_labels

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = self.texts[idx]
        label_list = self.labels[idx]
        encoded_label = [1 if i in label_list else 0 for i in self.unique_labels]
        encoded_label = torch.tensor(encoded_label, dtype=torch.float)

        encoding = self.tokenizer.encode_plus(
            text,
            max_length=512,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_tensors='pt',
        )

        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': encoded_label
        }

# Model with classification head
class LegalBERTWithClassifier(nn.Module):
    def __init__(self, base_model_name, num_labels):
        super(LegalBERTWithClassifier, self).__init__()
        self.bert = AutoModel.from_pretrained(base_model_name)
        self.classifier = nn.Linear(self.bert.config.hidden_size, num_labels)

    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        cls_output = outputs.last_hidden_state[:, 0, :]
        logits = self.classifier(cls_output)
        return logits

# Load tokenizer and model
tokenizer = AutoTokenizer.from_pretrained('nlpaueb/legal-bert-base-uncased')
num_labels = len(unique_labels)
model = LegalBERTWithClassifier('nlpaueb/legal-bert-base-uncased', num_labels)

# Dataloaders
train_dataset = LegalDataset(train_texts, train_labels, tokenizer, unique_labels)
val_dataset = LegalDataset(val_texts, val_labels, tokenizer, unique_labels)
test_dataset = LegalDataset(test_texts, test_labels, tokenizer, unique_labels)

train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=16)
test_loader = DataLoader(test_dataset, batch_size=16)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.to(device)

# Training loop
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=2e-5)

# Ensure results directory exists
os.makedirs('./results(unfair_tos)', exist_ok=True)

# File to store results
results_file = './results(unfair_tos)/results.txt'

# Open file for writing results
with open(results_file, 'w') as f:
    # Write headers to the file
    f.write("Epoch\tLoss\tTrain Micro F1\tTrain Macro F1\tVal Micro F1\tVal Macro F1\tTest Micro F1\tTest Macro F1\n")

for epoch in range(10):
    model.train()
    total_loss = 0
    for batch in train_loader:
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)

        optimizer.zero_grad()
        logits = model(input_ids, attention_mask)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch {epoch + 1} | Training Loss: {total_loss / len(train_loader):.4f}")

    # Get embeddings
    def get_embeddings(loader):
        model.eval()
        embeddings = []
        labels = []
        with torch.no_grad():
            for batch in loader:
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                labels_batch = batch['labels'].cpu().numpy()

                outputs = model.bert(input_ids=input_ids, attention_mask=attention_mask)
                pooled_output = outputs.last_hidden_state[:, 0, :].cpu().numpy()

                embeddings.extend(pooled_output)
                labels.extend(labels_batch)
        return np.array(embeddings), np.array(labels)

    train_embeddings, train_labels = get_embeddings(train_loader)
    val_embeddings, val_labels = get_embeddings(val_loader)
    test_embeddings, test_labels = get_embeddings(test_loader)

    # SVM pipeline
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('svm', OneVsRestClassifier(SVC(probability=True)))
    ])
    pipeline.fit(train_embeddings, train_labels)

    # F1 score function
    def calculate_f1(embeddings, labels, thresholds):
        probas = pipeline.predict_proba(embeddings)
        predictions = (probas > thresholds).astype(int)
        micro_f1 = f1_score(labels.flatten(), predictions.flatten(), average='micro')
        macro_f1 = f1_score(labels.flatten(), predictions.flatten(), average='macro')
        return micro_f1, macro_f1

    # Threshold tuning
    best_thresholds = [0.5] * num_labels
    best_macro_f1 = 0

    for i in range(num_labels):
        for threshold in np.arange(0.1, 1.0, 0.1):
            thresholds = best_thresholds[:]
            thresholds[i] = threshold
            micro_f1, macro_f1 = calculate_f1(val_embeddings, val_labels, thresholds)
            if macro_f1 > best_macro_f1:
                best_macro_f1 = macro_f1
                best_thresholds = thresholds[:]

    # Calculate F1 scores for each epoch
    train_micro_f1, train_macro_f1 = calculate_f1(train_embeddings, train_labels, best_thresholds)
    val_micro_f1, val_macro_f1 = calculate_f1(val_embeddings, val_labels, best_thresholds)
    test_micro_f1, test_macro_f1 = calculate_f1(test_embeddings, test_labels, best_thresholds)

    print(f"Epoch {epoch + 1} | Train Micro F1: {train_micro_f1:.4f}, Macro F1: {train_macro_f1:.4f}")
    print(f"Epoch {epoch + 1} | Val Micro F1: {val_micro_f1:.4f}, Macro F1: {val_macro_f1:.4f}")
    print(f"Epoch {epoch + 1} | Test Micro F1: {test_micro_f1:.4f}, Macro F1: {test_macro_f1:.4f}")

    # Save results to the file
    with open(results_file, 'a') as f:
        f.write(f"{epoch+1}\t{total_loss / len(train_loader):.4f}\t{train_micro_f1:.4f}\t{train_macro_f1:.4f}\t"
                f"{val_micro_f1:.4f}\t{val_macro_f1:.4f}\t{test_micro_f1:.4f}\t{test_macro_f1:.4f}\n")

print("Results saved to ./results/results.txt")

# Final Evaluation
train_micro_f1, train_macro_f1 = calculate_f1(train_embeddings, train_labels, best_thresholds)
val_micro_f1, val_macro_f1 = calculate_f1(val_embeddings, val_labels, best_thresholds)
test_micro_f1, test_macro_f1 = calculate_f1(test_embeddings, test_labels, best_thresholds)

print(f"\n📊 Final Scores:")
print(f"Train Micro F1: {train_micro_f1:.4f}, Macro F1: {train_macro_f1:.4f}")
print(f"Val Micro F1: {val_micro_f1:.4f}, Macro F1: {val_macro_f1:.4f}")
print(f"Test Micro F1: {test_micro_f1:.4f}, Macro F1: {test_macro_f1:.4f}")
