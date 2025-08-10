import os
import cv2

def force_all_images_to_rgb(base_path, splits=['train', 'val', 'test'], labels=['real', 'fake']):
    for split in splits:
        for label in labels:
            folder_path = os.path.join(base_path, split, label)
            if not os.path.isdir(folder_path):
                print("Skipping missing:", folder_path)
                continue
            for fname in os.listdir(folder_path):
                fpath = os.path.join(folder_path, fname)
                # Always load as color (3-channel)
                img = cv2.imread(fpath, cv2.IMREAD_COLOR)
                if img is not None:
                    # Overwrite the image as proper RGB even if grayscale
                    cv2.imwrite(fpath, img)
                else:
                    print("Could not read:", fpath)

# Update this to match your splits parent directory:
base_path = 'C:/Projects/SIH_2025/DATA_Splits'
force_all_images_to_rgb(base_path)
print("All images have been forced to RGB and saved.")
