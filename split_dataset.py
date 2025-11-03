import os
import shutil
import random

source_folder = '/Users/sumondebnath/Documents/facemask1/images'
dataset_folder = '/Users/sumondebnath/Documents/facemask1/dataset'

os.makedirs(os.path.join(dataset_folder, 'with_mask'), exist_ok=True)
os.makedirs(os.path.join(dataset_folder, 'without_mask'), exist_ok=True)

files = [f for f in os.listdir(source_folder) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
random.shuffle(files)

# Random split: first 50% mask, rest no mask
split_index = len(files)//2
for f in files[:split_index]:
    shutil.copy(os.path.join(source_folder, f), os.path.join(dataset_folder, 'with_mask'))
for f in files[split_index:]:
    shutil.copy(os.path.join(source_folder, f), os.path.join(dataset_folder, 'without_mask'))

print("Dataset split done!")
