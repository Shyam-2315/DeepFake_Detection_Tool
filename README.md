# DeepFake_Detection_Tool
DeepFake_Detection_Tool
Overview
DeepFake_Detection_Tool is an open-source Python project for detecting deepfake images and videos using deep learning models. It provides modular scripts and pre-trained models to process media and identify whether content is genuine or manipulated.

Features
Deep learning-based detection: Utilizes CNN models for high-accuracy classification.

Pre-trained model weights: Ships with several .pth files for quick evaluation.

Modular code: Independent modules for data preprocessing, splitting, and inference.

Camera input support: Capture and analyze real-time phone camera video/images.

CUDA compatibility: Seamless GPU utilization for faster performance.

Easy integration and extension: Designed for experimentation and further model improvements.

Folder Structure
.vscode/ – Editor settings for VSCode.

Documentation/ – Additional docs (if available).

Model/ – Model-related resources and scripts.

outputs/ – Stores result outputs from detection runs.

Copy.py, Split.py, preprocessing.py, rgb.py, Phone_Camera.py, cuda_checker.py – Main functional scripts.

*.pth – Pre-trained model weights.

Requirements
Python 3.8+

PyTorch

Other dependencies as required (see code comments or future requirements.txt)

Usage
Clone the repository:

text
git clone https://github.com/Shyam-2315/DeepFake_Detection_Tool.git
Set up dependencies:

text
pip install torch  # and any others as needed
Run preprocessing:

text
python preprocessing.py
Detect deepfakes:

For images/videos, use relevant script (Copy.py, Phone_Camera.py, etc.).

Check GPU availability:

text
python cuda_checker.py
Model Details
The tool includes multiple CNN-based model checkpoints (e.g., deepfake_detector_cnn_final_fulltrain.pth, best_deepfake_model_fulltrain.pth). You can use these for immediate inference or retrain with new data.

Contributing
Fork the repository and submit a pull request with your improvements or new features.

License
This project is licensed under the MIT License.
