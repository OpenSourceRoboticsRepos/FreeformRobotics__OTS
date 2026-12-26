# CLAUDE.md

OTS (Object-to-Scene, IROS 2021): indoor scene recognition from object features. A fixed ADE20K
segmentation network (ResNet50-dilated + PPM) gives, for each of 150 object classes, a
score-weighted mean of 1024-d features; two object attention blocks (OAM) and a strip depthwise
convolution (GRAM) turn them into one scene vector, and a linear layer gives the scene class.
Only inference code and weights are released (no training script).

## Files
- `main.py`: class `main`, 5-scale segmentation, feature aggregation, accuracy over a folder `<root>/<class>/<image>`
- `functions.py`: arguments, loading; `dataset.py`: image scaling (short side 300 to 600)
- `models/models.py` (segmentation), `models/ots.py` (OAM, GRAM, classifier), `lib/nn` (sync batch norm)
- `config/resnet.yaml`: scales and segmentation weights; `data/*.txt`: class lists

## Run (upstream)
`python main.py --imgs <set>/val --cls-file data/places365_7.txt --ckpt ckpt/resnet50_7.pth.tar`
The label is the name of the image's folder and is used only to count correct answers. CUDA is required.

## Docker (replication)
Usage is in the header of `Dockerfile`.
- `docker/fetch_data.sh`: weights (Google Drive), Places365 val_256 (MIT), SUN RGB-D (Princeton); checks `weights.sha256`
- `docker/prepare_data.py`: class folders for places7, places14, bedchamber (information only) and sun (official test split)
- `docker/eval_ots.py`: the authors' network and loop, one CSV per set, comparison with Tables II, III, IV
- `docker/device.py`: runs the upstream code on the CPU (`-e DEVICE=cpu`); `-e EVERY=50` uses every 50th image and gives no verdict
- About 0.9 s per image on a Quadro P3000, 2.5 GB of GPU memory.

<!-- osrr-prebuilt-image -->
- Prebuilt image (instead of building): the fork's GitHub Actions workflow (`.github/workflows/osrr-docker.yml`)
  builds this Dockerfile on every push to `osrr-replication` and publishes it as a public package (linux/amd64):
  `docker pull ghcr.io/opensourceroboticsrepos/freeformrobotics__ots:demo`
  `docker tag ghcr.io/opensourceroboticsrepos/freeformrobotics__ots:demo osrr/freeformrobotics__ots:demo`
  then use the same `docker run` command as above. The demo itself still runs locally (data/GPU as noted above).

## Notes
- `object_feature.view(1,1024,150,1)` in `main.py` reshapes a 150x1024 array without transposing it.
  The released weights are used with this layout; do not "fix" it.
- torch 1.8.1+cu111: the default CUDA 10.2 build of the first image stops on RTX 30 cards ("no kernel image is available").
