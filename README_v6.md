# Croatia OCT Segmentation – Vantage6 Compatible Package

This folder is a **vantage6-compatible** version of your Croatia OCT segmentation project.

### Contents

- `croatia/`
  - Original Croatia scripts, config, and helpers
  - `train.py` – new vantage6 entrypoint that:
    - Reads task input from Vantage6 (`INPUT_FILE`)
    - Updates `config.yaml` with the chosen `data_dir`, `output_dir`, image size, epochs and batch size
    - Runs:
      1. `scripts/Croatia_Masks_EDA.py`
      2. `scripts/Croatia_Segmentation_UNet.py`
      3. `scripts/Croatia_Evaluation1_1.py`
- `requirements.txt` – Python dependencies (original + TensorFlow + PyYAML)
- `Dockerfile` – builds the algorithm container
- `algorithm.json` – minimal metadata inside the image
- `algorithm_store_croatia.json` – template for registering the algorithm in the Vantage6 algorithm store

### Expected data layout on the node

On each Vantage6 node, the **user volume** should contain your Croatia OCT data, for example:

```text
/var/lib/docker/volumes/<node-name>-user-vol/_data/
    croatia_patients_cropped/
        patient_01/
            raw/...
            mask/...
        patient_02/
            raw/...
            mask/...
        ...
```

Inside the container this volume is mounted at `/mnt/data`, so the default configuration is:

- `data_dir = /mnt/data`
- Cropped images: `/mnt/data/croatia_patients_cropped`
- Outputs (models, plots, metrics): `/mnt/data/output`

You can override `data_dir`, `output_dir`, `img_size`, `epochs` and `batch_size` via the **function parameters** in Vantage6 (see `algorithm_store_croatia.json`).

### Build and push (example)

```bash
# From the folder containing Dockerfile and requirements.txt
docker build -t raru123/v6-croatia-segmentation:latest .
docker push raru123/v6-croatia-segmentation:latest
```

Then import `algorithm_store_croatia.json` into your Vantage6 server UI, and create a task calling
the `train` function for the collaboration that has the Croatia nodes.
