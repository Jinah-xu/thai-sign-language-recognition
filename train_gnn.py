import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
import os
from tqdm import tqdm
import numpy as np

from configs import *
from dataset import TSLGraphDataset
from model import STGCN

TRAIN_MODE = 'FINETUNE'  #PRETRAIN or FINETUNE

if TRAIN_MODE == 'PRETRAIN':
    DATA_FOLDER = 'data/landmarks_json_msasl' 
    NUM_CLASSES = 1000
    SAVE_PATH = 'stgcn_msasl.pth'
    LOAD_WEIGHTS = None
    EPOCHS = 100

elif TRAIN_MODE == 'FINETUNE':
    DATA_FOLDER = 'data/landmarks_json_tsl'   
    NUM_CLASSES = 92                 
    SAVE_PATH = 'stgcn_finetune.pth'    
    LOAD_WEIGHTS = 'stgcn_msasl.pth' 
    EPOCHS = 100
    LR = 1e-3

DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"--- Running Mode: {TRAIN_MODE} ---")
print(f"Using Device: {DEVICE}")

def load_data_paths():
    all_data = []
    
    items = os.listdir(DATA_FOLDER)
    flat_files = [f for f in items if f.endswith('.npy') or f.endswith('.json')]
    
    if len(flat_files) > 0:
        print(f"[{TRAIN_MODE}] Detected FLAT Structure (Files) in {DATA_FOLDER}")
        
        class_set = set()
        temp_data = []
        
        for f in flat_files:
            name_no_ext = os.path.splitext(f)[0]
            
            parts = name_no_ext.split('_')
            if len(parts) > 1 and parts[-1].isdigit():
                class_name = "_".join(parts[:-1])
            else:
                class_name = name_no_ext
                
            class_set.add(class_name)
            temp_data.append((os.path.join(DATA_FOLDER, f), class_name))
            
        sorted_classes = sorted(list(class_set))
        class_map = {cls: i for i, cls in enumerate(sorted_classes)}
        
        print(f"--> Inferred Classes: {sorted_classes}")
        
        for file_path, cls_name in temp_data:
            all_data.append((file_path, class_map[cls_name]))

    else:
        print(f"[{TRAIN_MODE}] Detected FOLDER Structure in {DATA_FOLDER}")
        classes = sorted([d for d in items if os.path.isdir(os.path.join(DATA_FOLDER, d))])
        class_map = {cls: i for i, cls in enumerate(classes)}
        
        print(f"--> Found Classes: {classes}")
        
        for cls in classes:
            cls_path = os.path.join(DATA_FOLDER, cls)
            for f in os.listdir(cls_path):
                if f.endswith('.npy') or f.endswith('.json'):
                    all_data.append((os.path.join(cls_path, f), class_map[cls]))

    print(f"--> Loaded {len(all_data)} samples from {len(class_map)} classes.")
    return all_data

def main():
    data_list = load_data_paths()
    if len(data_list) == 0:
        print("Error: No data found. Check path!")
        return

    train_list, val_list = train_test_split(data_list, test_size=0.2, random_state=42)
    train_loader = DataLoader(TSLGraphDataset(train_list, augment=True), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(TSLGraphDataset(val_list, augment=False), batch_size=BATCH_SIZE, shuffle=False)
    
    model = STGCN(num_classes=NUM_CLASSES, in_channels=3, dropout=0.5).to(DEVICE)
    
    if TRAIN_MODE == 'FINETUNE' and LOAD_WEIGHTS and os.path.exists(LOAD_WEIGHTS):
        print(f"Loading Pretrained: {LOAD_WEIGHTS}")
        pretrained_dict = torch.load(LOAD_WEIGHTS, map_location=DEVICE)
        model_dict = model.state_dict()
        pretrained_dict = {k: v for k, v in pretrained_dict.items() if 'fc' not in k and k in model_dict}
        model_dict.update(pretrained_dict)
        model.load_state_dict(model_dict)
        print("--> Weights Loaded (FC Reset)")
        
    optimizer = optim.Adam(model.parameters(), lr=LR)
    criterion = nn.CrossEntropyLoss()
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', patience=5, factor=0.5)

    best_acc = 0.0
    
    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0.0
        
        for x, y in tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}"):
            x, y = x.to(DEVICE), y.to(DEVICE)
            
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(DEVICE), y.to(DEVICE)
                out = model(x)
                _, pred = torch.max(out, 1)
                correct += (pred == y).sum().item()
                total += y.size(0)
        
        val_acc = correct / total if total > 0 else 0
        avg_loss = train_loss / len(train_loader) if len(train_loader) > 0 else 0
        print(f"Loss: {avg_loss:.4f} | Val Acc: {val_acc:.4f}")
        
        scheduler.step(val_acc)
        
        if val_acc >= best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), SAVE_PATH)
            print(f"--> Saved Best Model to {SAVE_PATH}")

if __name__ == "__main__":
    main()