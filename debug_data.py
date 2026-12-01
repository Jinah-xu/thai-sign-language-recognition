import torch
from torch.utils.data import DataLoader
from dataset import TSLGraphDataset
from train_gnn import load_data_paths
import numpy as np

from configs import *

def check_data():
    print("--- 🕵️‍♂️ DEBUGGING DATA LOADER ---")
    
    data_list = load_data_paths()
    if len(data_list) == 0:
        print("!No data found!")
        return

    print(f"Total files: {len(data_list)}")

    dataset = TSLGraphDataset(data_list)
    loader = DataLoader(dataset, batch_size=1, shuffle=True)

    print("\nChecking first 5 samples...")
    
    non_zero_count = 0
    
    for i, (x, y) in enumerate(loader):
        if i >= 5: break
        
        x_np = x.numpy()
        
        print(f"\nSample {i+1}: Label {y.item()}")
        print(f"  - Shape: {x_np.shape}")
        print(f"  - Max value: {x_np.max():.4f}")
        print(f"  - Min value: {x_np.min():.4f}")
        print(f"  - Mean value: {x_np.mean():.4f}")
        
        if x_np.max() == 0 and x_np.min() == 0:
            print("   WARNING: This sample is ALL 0 (Empty)!")
        else:
            print("  ✅Data looks valid (Contains non-zero values).")
            non_zero_count += 1
            
    print("-" * 30)
    if non_zero_count == 0:
        print(" CRITICAL: Your dataloader is returning only ZEROS.")
        print("   The JSON parser is failing silently.")
    else:
        print(" Data loading seems fine.")
        print("   The problem is likely 'Too few samples per class'.")

if __name__ == "__main__":
    import builtins
    builtins.TRAIN_MODE = 'PRETRAIN'
    from train_gnn import load_data_paths, DATA_FOLDER
    
    
    check_data()