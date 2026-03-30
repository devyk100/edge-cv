venv\Scripts\activate
source venv/bin/activate
pip freeze > requirements.txt

pip install --pre torch torchvision torchaudio --index-url https://download.pytorch.org/whl/nightly/cu121 
for python 3.13
pip install dotenv
pip install opencv-python
pip install pycocotools



pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121


python -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121


py -3.11 -m venv venv-w
python -m pip install --upgrade pip
python -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
python -m pip install opencv-python numpy tqdm


python -m enhancement.train_enhancement --target target_clahe --out enhancement/model_clahe.pth