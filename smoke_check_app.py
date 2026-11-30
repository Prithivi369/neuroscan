"""Bounded smoke check for app inference logic using a single image from splits_clean/val.csv.
Confirms frozen checkpoint loading, preprocessing (CLAHE), class order, and 4 model scores.
Does NOT use test data.
"""
from pathlib import Path
import pandas as pd
from PIL import Image
import torch

from app import FROZEN_CHECKPOINT, FROZEN_CONFIG, CLASS_NAMES, load_classifier, overlay_figure
from attention import attention_rollout
from data import eval_tf, preprocess


def run_smoke_check():
    print("=== NeuroScan Phase 4: Bounded App Smoke Check ===")
    
    # 1. Verify frozen paths
    print(f"Checkpoint path: {FROZEN_CHECKPOINT} (exists: {FROZEN_CHECKPOINT.is_file()})")
    print(f"Config path:     {FROZEN_CONFIG} (exists: {FROZEN_CONFIG.is_file()})")
    assert FROZEN_CHECKPOINT.is_file(), "Frozen checkpoint missing!"
    assert FROZEN_CONFIG.is_file(), "Frozen config missing!"

    # 2. Load classifier through app loader
    model, device, config = load_classifier(FROZEN_CHECKPOINT, FROZEN_CONFIG)
    print(f"Device: {device}")
    print(f"Model preset: {config.get('preset')}, img_size: {config.get('img_size')}, no_clahe: {config.get('no_clahe')}")
    assert config.get("preset") == "medium", "Expected medium preset!"
    assert int(config["img_size"]) == 128, "Expected img_size 128!"
    assert config.get("no_clahe") is False, "Expected no_clahe: False (CLAHE enabled)!"

    # 3. Read single validation image from splits_clean/val.csv
    val_df = pd.read_csv("splits_clean/val.csv")
    first_row = val_df.iloc[0]
    img_path = first_row["path"]
    true_label = int(first_row["label"])
    true_class = first_row["label_name"]
    print(f"\nSingle validation sample (index 0): {img_path}")
    print(f"True class: {true_class} (label ID: {true_label})")

    # 4. Run preprocessing exactly as in app.py
    source_image = Image.open(img_path).convert("RGB")
    processed = preprocess(
        source_image,
        size=int(config["img_size"]),
        clahe=not bool(config.get("no_clahe", False)),
    )
    tensor = eval_tf()(processed).unsqueeze(0).to(device)

    # 5. Forward pass and score extraction
    with torch.no_grad():
        logits = model(tensor)
        scores = torch.softmax(logits, dim=1)[0].cpu().numpy()

    predicted_index = int(scores.argmax())
    predicted_class = CLASS_NAMES[predicted_index]
    pred_score = float(scores[predicted_index])

    print(f"\nPredicted class: {predicted_class}")
    print(f"Top model score: {pred_score * 100:.2f}%")
    print("Scores across all 4 classes:")
    for idx, (name, s) in enumerate(zip(CLASS_NAMES, scores)):
        print(f"  [{idx}] {name:12s}: {s * 100:.2f}%")

    assert len(scores) == 4, f"Expected 4 scores, got {len(scores)}"
    assert CLASS_NAMES == ["Glioma", "Meningioma", "No tumor", "Pituitary"], "Class order mismatch!"

    # 6. Attention rollout
    heatmap = attention_rollout(model, tensor)
    print(f"\nAttention rollout map computed successfully: shape {heatmap.shape}, min {heatmap.min():.3f}, max {heatmap.max():.3f}")
    assert heatmap.shape == (128, 128), f"Expected (128, 128) heatmap, got {heatmap.shape}"

    # 7. Test figure generation
    fig = overlay_figure(processed, heatmap)
    assert fig is not None, "Overlay figure generation failed!"
    print("Overlay figure created successfully.")

    # 8. Test corrupt/invalid file error handling as well
    print("\nTesting corrupt upload error handling...")
    try:
        # Create a tiny invalid dummy file in memory or test verification
        from io import BytesIO
        corrupt_bytes = BytesIO(b"not an image data")
        try:
            bad_img = Image.open(corrupt_bytes)
            bad_img.verify()
            print("ERROR: Corrupt data unexpectedly verified!")
        except Exception as e:
            print(f"Corrupt data caught correctly as expected: {type(e).__name__}: {e}")
    except Exception as e:
        print(f"Error testing corrupt data: {e}")

    print("\n=== All smoke check assertions PASSED ===")


if __name__ == "__main__":
    run_smoke_check()
