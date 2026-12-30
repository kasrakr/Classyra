# Datasets

A dataset enters the catalog only after it has been validated and registered. Unfinished imports live in
`data/imports/` and are removed on registration or discard.

## Sources
| Source | Accepted | Rules |
|---|---|---|
| Tabular | `.csv`, `.xlsx`, `.parquet` | One file, a header row. `.xls` is not supported. You choose the target column(s) and task |
| Text | `.csv`, `.json`, `.jsonl` | You choose the text column(s) and label column(s) |
| Images | `.zip` or a folder | One folder per class (optionally under `train/`, `val/`, `test/`), or images with a manifest (below). Unreadable images are reported |
| Fashionpedia | The official files | Read from the inbox folder, never uploaded |
| Synthetic | Generated in the app | Marked as synthetic everywhere |

**Image manifest:** a UTF-8 file named `manifest.csv` or `labels.csv`, with a column for the file (`file`,
`filename`, `path` or `image`), a column for the label (`label` or `class`) and optionally `split`. A split
column filled for only some rows is ignored, and one file with two different labels is an error.

Limits (changeable in `.env`): 2 GiB per upload, 10 GiB expanded archive, 200,000 archive entries, 64 million
pixels per image, and 500 MiB of disk kept free. Archives with absolute paths, `..`, links or suspicious
compression ratios are rejected. File names are stored as information only; storage paths are generated.

## Fashionpedia
### Setup
1. Start the backend once, so that `data/inbox/fashionpedia/` exists.
2. From the [official repository](https://github.com/cvdfoundation/fashionpedia#images) download
   `train2020.zip`, `val_test2020.zip`, `instances_attributes_train2020.json` and
   `instances_attributes_val2020.json` into that folder. Do not unzip the archives.
3. Open **Datasets > Fashionpedia preset**, then validate and register.

The images are read where they are, so keep them there. Allow free disk space for the download and for crops,
and several GB of memory: the train annotation file is about 500 MB.

### What Classyra makes of it
- Every annotated garment or part becomes one **instance**, cut out by its bounding box when first needed.
- **Category** is a multiclass target. **Attributes** are a multilabel target. Choose one in the split's target.
- All instances of one source image stay in one split part; this is checked again before training.
- Instances with no recorded attribute are left out of attribute training and scoring.
- At import you can give the smallest number of official training instances an attribute needs to be kept, and
  in preprocessing the margin around each box (default 5%).
- Segmentation masks are kept in `segmentations.jsonl` but not used by the classifiers.

### Licence and sources
- The annotations are published under CC BY 4.0. Credit: Jia et al., *Fashionpedia: Ontology, Segmentation,
  and an Attribute Localization Dataset*, ECCV 2020 ([arXiv:2004.12276](https://arxiv.org/abs/2004.12276)).
- Fashionpedia does not own the photographs. They come from Flickr and free-licence photo sites, whose own
  terms apply. Check them before publishing any image or a model trained on them.
- The dataset is not part of this repository and must not be committed to it (`data/` is ignored).

### Test status
Tested with small generated files in the official layout (`backend/smoke.py` and the test suite). **Not yet
tested with the real download.** Validation opens only a sample of the images.

## Removing a dataset
**Delete metadata** keeps the files. **Delete local files** removes Classyra's copy; your Fashionpedia downloads
in the inbox are never deleted. Both ask you to type the dataset name.
