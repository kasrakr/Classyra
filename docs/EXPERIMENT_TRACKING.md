# Experiment tracking

## Model
- **Experiment:** one dataset version, one split, one target, an objective.
- **Run:** one execution. It is never rewritten by a later run; a repeat is a new run.
- **Artifact:** a file made by a run (model, checkpoints, logs, charts, predictions, reports).

SQLite holds the records, files hold the bulk. Run state comes from its background task, so a run whose
backend died reads as `interrupted`, never as still running.

## What a run records
Parameters, preprocessing steps and fitted state, seed, dataset fingerprint, split identity, library versions,
operating system, hardware, duration, log, validation metrics, and test metrics with the number of times the
test part was scored. A value that was not recorded is shown as not recorded.

## Files
Each file is registered with its size and SHA-256. It is offered only if it is on disk and served only if the
hash still matches. Models are written to disk, reloaded and compared before a run counts as successful.

## Comparison and baselines
2 to 8 runs side by side. Best values are marked only when dataset, target, classes, split and scored rows are
identical. A baseline is pinned per dataset version and target.

## Re-run
The check lists what blocks a repeat (missing data or model) and what changed in the environment. Table and
text files are compared by hash; image folders by file count and total size; Fashionpedia images in the inbox
are not re-checked. Changes must be accepted before a repeat starts.

## Reports
One list of blocks built from stored records, rendered to HTML (self-contained) and PDF, with measured
results, configuration and your notes in separate sections. PDF text covers Western European and Persian/Arabic
characters.

## Checkpoint resume (deep runs)
After every epoch the worker records the last and best checkpoints with their SHA-256. A cancelled, failed or
interrupted run keeps them. Resuming makes a new run that restores weights, optimizer, scheduler, early-stopping
state and random generators; on CPU the result matches an uninterrupted run. The old record is not changed.
Work inside an unfinished epoch is lost.

## Export and import
A ZIP with `experiment.json` (records, logs, split) and the stored predictions. It contains no dataset or model
files, because loading a model can mean unpickling it. Import requires a dataset with the same fingerprint,
checks the split against its own fingerprint, gives runs new IDs, and marks them as imported.

## Not included
No remote tracking server and no automatic sharing between computers.
