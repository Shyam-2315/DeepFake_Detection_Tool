import os
import cv2

input_dir = 'C:\\Projects\\SIH_2025\\dataset'
output_dir = 'C:\\Projects\\SIH_2025\\DATA_Preprocessed'
img_size = (224, 224)

for label in ['real', 'fake']:
    os.makedirs(os.path.join(output_dir, label), exist_ok=True)
    for img_name in os.listdir(os.path.join(input_dir, label)):
        img_path = os.path.join(input_dir, label, img_name)
        out_path = os.path.join(output_dir, label, img_name)
        img = cv2.imread(img_path)
        if img is not None:
            img = cv2.resize(img, img_size)
            cv2.imwrite(out_path, img)
