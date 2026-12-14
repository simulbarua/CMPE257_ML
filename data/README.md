# Experiment datasets

Run `python3 -m scripts.download_datasets` from the repository root to retrieve all three preprocessed datasets from the [ADRec release](https://github.com/Nemo-1024/ADRec/tree/0a30ef764cd85efa44f884a387198e9bf28c7d4c/datasets/data). The command uses the Python standard library and the project loader. For one dataset, add the corresponding option below.

| Dataset | Option | Local file |
|---|---|---|
| Amazon Baby | `--dataset baby` | `data/baby/dataset.pkl` |
| Amazon Beauty | `--dataset beauty` | `data/beauty/dataset.pkl` |
| MovieLens-100K | `--dataset ml-100k` | `data/ml-100k/dataset.pkl` |

The [catalog](../configs/datasets.json) pins the source URLs, SHA-256 checksums, and expected counts. The script checks each hash before loading the file, then checks the user, item, and split counts. If a local file fails verification, move it aside before retrying. For offline use, copy the files to the paths above and rerun the command to verify them.

The files preserve the authors’ item IDs and per-user train, validation, and test splits. See the [training guide](../docs/MULTI_DATASET_TRAINING.md) for notebook setup.

## Sources and usage

Dataset files stay local. See the [Amazon product data page](https://mcauleylab.ucsd.edu/public_datasets/data/amazon/datasets.html) for the Baby and Beauty collections. The [GroupLens MovieLens-100K license](https://files.grouplens.org/datasets/movielens/ml-100k-README.txt) requires acknowledgment in publications and separate permission for redistribution.
