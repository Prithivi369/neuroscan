# NeuroScan: AI-Based Brain Tumor Classification Using MRI Images

CCT brain MRI classifier trained from scratch, with attention rollout visualization and a Streamlit demo. The model classifies images into four dataset classes; it does not provide clinical guidance.

Files
- `split.py`    stratified train/val/test CSVs, removes exact duplicate images (leakage guard)
- `data.py`     grayscale -> CLAHE -> resize, training augmentation, and shared inference preprocessing
- `model.py`    4 classes, presets small/medium/large, NO pretrained weights
- `train.py`    AdamW + warmup/cosine, label smoothing, AMP on CUDA, early stop, best ckpt by val macro-F1
- `evaluate.py` test-set precision/recall/F1 + confusion matrix PNG
- `attention.py` attention rollout visualization for the actual CCT encoder and sequence pool
- `app.py` Streamlit upload, classification, class scores and attention overlay

Setup
    pip install torch torchvision timm scikit-learn matplotlib opencv-python-headless pillow pandas
    (RTX 2060: install the CUDA build of torch from pytorch.org. M4 Mac: plain `pip install torch` uses MPS.)

Dataset
    Kaggle tombackert/brain-tumor-mri-data (7,153 images, 4 classes, no official split).
    The current project data is already in `data/brain-tumor-mri-dataset/` and the split CSVs are in `splits/`.

Run order
    # Existing checkpoint: runs/exp1/best.pt (128px CCT trained from scratch).
    # Do not rerun the following training/evaluation commands unless you intend to
    # create new run outputs; evaluation writes into the selected run folder.
    python train.py --out runs/exp1 --preset small --img_size 128 --epochs 40 --bs 32 --workers 2
    python evaluate.py --run runs/exp1

Streamlit demo
    pip install -r requirements-app.txt
    streamlit run app.py

The default app paths are `runs/exp1/best.pt` and `runs/exp1/config.json`. You can change them in the sidebar. Attention rollout visualizes attention flow; it should not be presented as a causal explanation of the prediction.

Before training again, use a new `--out` folder so the existing checkpoint and logs remain intact.
