# data/

This folder is ignored by git except for this file.

Expected layout once A starts producing objects:

```
data/
  objects/<object_id>/      # per-object files, see src/srepair/io/schema.py
  splits/                   # frozen split lists (copied into configs/splits/ when frozen)
```

Large files (RGB renders, depth maps, SAM caches) stay on AWS / S3.
Only the small per-object `.npy` and `.json` files are synced to local machines.

Check every folder before using it:

```
python scripts/validate_object.py --all data/objects
```
