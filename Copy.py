import os
import shutil

input_dir = 'C:\\Projects\\SIH_2025\\Frames\\Real'
output_dir = 'C:\\Projects\\SIH_2025\\Dataset\\Real'
os.makedirs(output_dir, exist_ok=True)

for root, dirs, files in os.walk(input_dir):
    for fname in files:
        if fname.lower().endswith(('.jpg', '.png')):
            # Optionally, add the parent folder to filename to keep them unique
            video_name = os.path.basename(root)
            new_fname = f"{video_name}_{fname}"
            shutil.copy2(os.path.join(root, fname), os.path.join(output_dir, new_fname))

print("All Real images copied to a single folder.")
