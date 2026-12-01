import torch
from torch.utils.data import Dataset
import numpy as np
import json
import os

from configs import ALL_NODES, NUM_NODES, SEQ_LEN

class TSLGraphDataset(Dataset):
    def __init__(self, data_list, augment=True):
        """
        data_list: List of tuples (file_path, label_index)
        augment: เปิดใช้งาน Data Augmentation หรือไม่ (แนะนำให้ True ตอนเทรน)
        """
        self.data_list = data_list
        self.augment = augment

    def __len__(self):
        return len(self.data_list)

    def _augment_data(self, data):
        """
        Data Augmentation: สุ่มขยับท่าทาง (Scale & Shift)
        ช่วยให้โมเดลเก่งขึ้นแม้ข้อมูลน้อย
        """
        scale = np.random.uniform(0.9, 1.1)
        
        shift = np.random.uniform(-0.05, 0.05, size=3)
        
        augmented = (data * scale + shift).astype(np.float32)
        return augmented

    def __getitem__(self, idx):
        file_path, label = self.data_list[idx]
        
        try:
            if file_path.endswith('.npy'):
                raw_data = np.load(file_path)
            
            elif file_path.endswith('.json'):
                with open(file_path, 'r') as f:
                    data = json.load(f)
                
                if isinstance(data, dict) and 'frames' in data:
                    frames = data['frames']
                    parsed_frames = []
                    
                    for frame in frames:
                        frame_vec = np.zeros((543, 3), dtype=np.float32)
                        
                        def get_points(key, max_points):
                            if key in frame and frame[key]:
                                arr = np.array(frame[key])
                                if arr.ndim == 3: arr = arr[0] 
                                return arr[:max_points]
                            return None

                        pose = get_points('pose', 33)
                        if pose is not None: frame_vec[0:len(pose)] = pose

                        face = get_points('face', 468)
                        if face is not None: frame_vec[33:33+len(face)] = face

                        hands = get_points('hands', 42)
                        if hands is not None: 
                            start = 501
                            frame_vec[start:start+len(hands)] = hands
                        
                        parsed_frames.append(frame_vec)
                    
                    if not parsed_frames: raise ValueError("No frames found")
                    raw_data = np.array(parsed_frames)

                elif isinstance(data, list):
                    raw_data = np.array(data)
                elif isinstance(data, dict) and 'data' in data:
                     raw_data = np.array(data['data'])
                else:
                    raw_data = np.array(list(data.values())[0])

            else:
                raise ValueError(f"Unknown format: {file_path}")

            raw_data = raw_data.astype(np.float32)

            T = raw_data.shape[0]
            if T == 0: raise ValueError("Empty sequence")

            if raw_data.ndim == 2:
                if raw_data.shape[1] == 1629:
                    reshaped_data = raw_data.reshape(T, 543, 3)
                elif raw_data.shape[1] == 543*3:
                     reshaped_data = raw_data.reshape(T, 543, 3)
                else:
                    return self._get_empty_sample(label)
            elif raw_data.ndim == 3:
                reshaped_data = raw_data
            else:
                return self._get_empty_sample(label)

            filtered_data = reshaped_data[:, ALL_NODES, :] 

            nose_pos = filtered_data[:, 0:1, :] 
            filtered_data = filtered_data - nose_pos

            if self.augment and T > 10 and np.random.rand() > 0.5:
                filtered_data = self._augment_data(filtered_data)

            if T < SEQ_LEN:
                pad_len = SEQ_LEN - T
                pad = np.zeros((pad_len, NUM_NODES, 3), dtype=np.float32)
                final_data = np.concatenate((filtered_data, pad), axis=0)
            else:
                start = np.random.randint(0, T - SEQ_LEN + 1)
                final_data = filtered_data[start : start + SEQ_LEN, :, :]

            final_data = final_data.reshape(SEQ_LEN, -1).astype(np.float32)
            return torch.tensor(final_data), torch.tensor(label, dtype=torch.long)

        except Exception as e:
            return self._get_empty_sample(label)

    def _get_empty_sample(self, label):
        """คืนค่าว่างถ้าไฟล์เสีย (กัน Training Crash)"""
        return torch.zeros((SEQ_LEN, NUM_NODES * 3), dtype=torch.float32), torch.tensor(label, dtype=torch.long)