The purpose of this folder is for training data and related scripts

/Datasets contains the raw .parquet files

Full references the whole collection of data
Partial means some subset

Full should be unchanged from the dataset found on https://www.kaggle.com/datasets/wikimedia-foundation/wikipedia-structured-contents/data at the /enwiki/data directory
Partial is just whatever you want to parse at a given moment for testing/ development purposes

/Parsed is whats going into the model

Same Full/Partial convention

Scripts are just the related scripts to turn Datasets into Parsed files
source .venv/bin/activate

To train the vocabulary on the current training dataset, run the following from the repository root:
```bash
python3 Training/Scripts/train_bpe.py `Training/Parsed/Partial` --vocab-size 1024 --max-bytes 4000000
```
