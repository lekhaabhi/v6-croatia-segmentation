import os
import json
import argparse
import traceback
import yaml

# -----------------------------
# Vantage6 task input handling
# -----------------------------

def read_task_input():
    """
    Try to read the Vantage6 task input JSON from several possible locations.
    Returns a dict or None.
    """
    candidates = []
    # Preferred: official env var exposed by vantage6
    env_input = os.getenv("INPUT_FILE")
    if env_input:
        candidates.append(env_input)

    # Legacy / convenience fallbacks
    v6_input = os.getenv("V6_INPUT_FILE")
    if v6_input:
        candidates.append(v6_input)

    candidates.extend([
        "/input/task.json",
        "/mnt/input.json",
        "/data/input.json",
    ])

    for path in candidates:
        if path and os.path.exists(path):
            try:
                with open(path, "r") as f:
                    return json.load(f)
            except Exception:
                traceback.print_exc()
    return None

# -----------------------------
# Croatia OCT pipeline runner
# -----------------------------

def run_croatia_pipeline(data_dir, output_dir, img_size, epochs, batch_size):
    """
    Update config.yaml with the provided settings, then run:
      1) Croatia_Masks_EDA
      2) Croatia_Segmentation_UNet
      3) Croatia_Evaluation1_1
    """
    here = os.path.dirname(os.path.abspath(__file__))
    os.chdir(here)  # ensure scripts find config.yaml

    cfg_path = os.path.join(here, "config.yaml")
    if os.path.exists(cfg_path):
        with open(cfg_path, "r") as f:
            cfg = yaml.safe_load(f) or {}
    else:
        cfg = {}

    # Update paths and hyperparameters
    cfg["data_path"] = data_dir
    cfg["path_to_cropped_images"] = os.path.join(data_dir, "croatia_patients_cropped")
    cfg["output_path"] = output_dir
    cfg["input_size"] = [img_size, img_size]
    cfg["epochs"] = int(epochs)
    cfg["batch_size"] = int(batch_size)

    with open(cfg_path, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    # Import scripts after config.yaml has been updated
    from scripts import Croatia_Masks_EDA   # noqa: F401
    from scripts import Croatia_Segmentation_UNet  # noqa: F401
    from scripts import Croatia_Evaluation1_1      # noqa: F401

    # All three scripts execute their logic at import-time using config.yaml.
    # No further action needed here.

def main():
    parser = argparse.ArgumentParser(description="Croatia OCT segmentation - Vantage6 entrypoint")
    parser.add_argument("--data_dir", type=str, default="/mnt/data",
                        help="Root directory where Croatia OCT data is mounted")
    parser.add_argument("--output_dir", type=str, default="/mnt/data/output",
                        help="Directory to write model, logs and evaluation artifacts")
    parser.add_argument("--img_size", type=int, default=512,
                        help="Input image size (height=width)")
    parser.add_argument("--epochs", type=int, default=40,
                        help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=8,
                        help="Batch size for training")

    args = parser.parse_args()

    # Override with Vantage6 task input if present
    task_input = read_task_input()
    method = "train"
    if task_input:
        method = task_input.get("method", "train")
        kwargs = task_input.get("kwargs", {}) or {}
        for k, v in kwargs.items():
            if hasattr(args, k):
                setattr(args, k, v)

    if method != "train":
        raise ValueError(f"Unknown method '{method}'. Only 'train' is supported.")

    # Run the full Croatia pipeline
    run_croatia_pipeline(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        img_size=args.img_size,
        epochs=args.epochs,
        batch_size=args.batch_size,
    )

    # Write a small JSON result so the server can show something useful
    result = {
        "status": "ok",
        "data_dir": args.data_dir,
        "output_dir": args.output_dir,
        "img_size": args.img_size,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "message": "Croatia OCT segmentation pipeline finished."
    }
    out_file = os.getenv("OUTPUT_FILE")
    if out_file:
        try:
            with open(out_file, "w") as f:
                json.dump(result, f)
        except Exception:
            traceback.print_exc()

if __name__ == "__main__":
    main()
