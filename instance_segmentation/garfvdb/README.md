# GARƒVDB

Scale-conditioned instance segmentation for Gaussian splats using ƒVDB.

GARƒVDB training, the portable `.garfvdb` bundle format and the interactive viewer are part of
[ƒVDB Reality Capture](https://github.com/openvdb/fvdb-reality-capture) (`frgs segment-instances` and
`frgs show`). This directory holds what Reality Capture doesn't provide: clustering a bundle into
discrete segments, exporting those segments as PLY files, and the NVOS benchmark evaluation.

## Setup

```bash
conda env create -f garfvdb_environment.yml
conda activate fvdb_garfvdb
pip install -e .
```

The environment installs ƒVDB Core and ƒVDB Reality Capture 0.7 or later, plus cuML for clustering.

## Train a GARƒVDB bundle

GARƒVDB trains on an existing Reality Capture reconstruction of the same posed-image dataset. This
example uses the Safety Park dataset:

```bash
frgs download safety_park

frgs reconstruct data/safety_park/ \
    --run-name safety_park \
    --tx.image-downsample-factor 2 \
    --out-path safety_park.ply

frgs segment-instances data/safety_park/ \
    --reconstruction-path safety_park.ply \
    --out-path safety_park.garfvdb \
    --run-name safety_park_instances \
    --tx.image-downsample-factor 2 \
    --use-every-n-as-val 80 \
    --io.use-tensorboard \
    --io.save-images-to-tensorboard \
    --io.save-images \
    --cfg.max-epochs 300
```

`train_segmentation.py` runs the same command and takes the same arguments.

Monitor training with TensorBoard (`tensorboard --logdir frgs_logs`), or add `--viewer` to watch the
segmentation features in the ƒVDB viewer at http://localhost:8080 while training runs.

The resulting `safety_park.garfvdb/` directory contains:

- `manifest.json`, with the `fvdb_reality_capture.garfvdb` schema name and integer `schema_version`
- `encoder.nvdb`, with the ordered encoder topologies and learned voxel features
- `network.safetensors`, with the dense network and scale-normalization tensors
- `gaussians.ply`, with the filtered Gaussians the feature field was trained with, and the
  reconstruction's camera metadata

To continue a run from one of its training checkpoints:

```bash
frgs resume frgs_logs/safety_park_instances/checkpoints/<step>/train_ckpt.pt \
    --out-path safety_park-resumed.garfvdb
```

Checkpoints from earlier versions of this example (`train_ckpt.pt` files written by the old
`train_segmentation.py`) can't be loaded; train a new bundle instead.

## View the feature field

```bash
frgs show safety_park.garfvdb --scale-fraction 0.1 --mask-blend 0.5
# Open http://localhost:8080/
```

`view_checkpoint.py` runs the same command and takes the same arguments.

## Cluster into segments

These scripts cluster the Gaussians' affinity features at one grouping scale with cuML
(PCA, UMAP, then HDBSCAN). The scale is a fraction of the bundle's maximum grouping scale.

Show each cluster as its own Gaussian splat in the viewer:

```bash
python visualize_segmentation_clusters.py -s safety_park.garfvdb --scale 0.1
```

Export segments as Gaussian splat PLY files, for example as input to
[segment_mesh_extraction](../../segment_mesh_extraction):

```bash
python extract_segments.py -s safety_park.garfvdb -o segments/ --n 5 --cluster-scale 0.1
```

## NVOS evaluation

`evaluation/` reproduces the NVOS benchmark (novel view object segmentation on LLFF scenes).
`evaluation/download_data.py` downloads the NVOS labels.

1. Reconstruct each scene and train a GARƒVDB bundle on it. Each scene's ground-truth test view is
   left out of GARƒVDB training. Results go to `nvos_results/reconstructions/<scene>.ply` and
   `nvos_results/segmentations/<scene>.garfvdb`:

   ```bash
   python evaluation/run_nvos_pipeline.py --dataset-root /path/to/nvos/scenes --output-root nvos_results
   ```

   The NVOS scenes' COLMAP cameras include a small radial distortion term, but the NVOS masks are
   defined on the original images, so the pipeline treats the cameras as pinhole cameras.
   Reconstructions of distorted cameras also don't densify in fvdb-reality-capture 0.7.
   `--no-pinhole-cameras` keeps the distortion.

2. Evaluate the bundles against the NVOS masks:

   ```bash
   python evaluation/eval_nvos.py --nvos-root /path/to/nvos --results-root nvos_results
   ```

   Use `--input-mode points` to query with the SAGA v2 input points in
   `evaluation/saga_v2_input_points.json` instead of the NVOS scribbles. See
   `python evaluation/eval_nvos.py --help` for the other options.
