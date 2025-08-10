import os
import random
import shutil

def split_dataset(input_dir, output_dir, split_ratios, labels=['real', 'fake']):
    splits = ['train', 'val', 'test']
    for label in labels:
        folder_path = os.path.join(input_dir, label)
        if not os.path.exists(folder_path):
            print(f"Warning: Folder for label '{label}' does not exist at: {folder_path}")
            continue

        images = [f for f in os.listdir(folder_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        random.shuffle(images)

        n = len(images)
        train_end = int(split_ratios[0] * n)
        val_end = train_end + int(split_ratios[1] * n)

        split_files = {
            'train': images[:train_end],
            'val': images[train_end:val_end],
            'test': images[val_end:]
        }

        for split in splits:
            split_folder = os.path.join(output_dir, split, label)
            os.makedirs(split_folder, exist_ok=True)
            for img in split_files[split]:
                src_path = os.path.join(folder_path, img)
                dst_path = os.path.join(split_folder, img)
                shutil.copy2(src_path, dst_path)

    print(f"Dataset split completed. Data copied into '{output_dir}' with train, val, and test subfolders.")

# Example usage:
input_dir = r'C:\\Projects\\SIH_2025\\DATA_Preprocessed'
output_dir = r'C:\\Projects\\SIH_2025\\DATA_Splits'
split_ratios = [0.7, 0.15, 0.15]
split_dataset(input_dir, output_dir, split_ratios)
