# Data

Datasets are **not** committed. Load them in Google Colab; only small test
samples (a few hundred rows) go in `data/samples/`.

| Dataset | Source | Used for |
| --- | --- | --- |
| harpomaxx/dga-detection (`argencon.csv.gz`) | https://huggingface.co/datasets/harpomaxx/dga-detection | Main training and test data |
| Tranco top 1M | https://tranco-list.eu/ | Fresh legitimate domains for false-positive testing |
| Dictionary-based DGAs | https://zenodo.org/record/4010620 | Hard-case testing |

Colab example:

```python
import pandas as pd
url = "https://huggingface.co/datasets/harpomaxx/dga-detection/resolve/main/argencon.csv.gz"
df = pd.read_csv(url, compression="gzip")
df["is_dga"] = (~df["label"].str.contains("normal")).astype(int)
```

Don't use the Hugging Face loader's predefined train/test/validation splits: its script slices the file in order without shuffling, so the splits can be skewed by malware family. Make a stratified split instead.
