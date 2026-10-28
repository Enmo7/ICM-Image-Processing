"""Where files live. Every script reads and writes through these functions, nowhere else.

Contract (dataset = "real", "coco", "visdrone", ...):
    <data>/<manifest file>                      rows: id, file, width, height, group
    <data>/<file>                               reference image (PNG for the real
                                                frames; COCO's own JPEG for COCO)
    <data>/decoded/<codec>/<setting>/<file>.png decoded image, ORIGINAL size, lossless
    <results>/<codec>/<setting>/bpp.json        {image_id: bits per ORIGINAL pixel}
    <results>/<codec>/<setting>/extras.json     {image_id: {bpp_payload, psnr, enc_s,
                                                dec_s}} (optional, codec-dependent)
    <results>/<codec>/<setting>/dets_<tag>.json COCO detections of detector <tag>
    <results>/<codec>/<setting>/provenance*.json what produced them
    <results>/reference/none/                   the detector on the reference images

Decoded images are always PNG, whatever the reference format: a decoded frame saved as
JPEG would add a second, invisible compression. Paths inside manifests are POSIX
("a/b.png"), so a manifest written on Windows works on Linux and inside containers.
"""
from pathlib import Path


def reference_path(data_dir, file):
    """The reference (uncompressed, or original) image of one manifest row."""
    return Path(data_dir) / file


def decoded_path(data_dir, codec, setting, file):
    """Where a codec stores its decoded version of one reference image."""
    return Path(data_dir) / "decoded" / codec / setting / Path(file).with_suffix(".png")


def setting_dir(results_dir, codec, setting):
    """Folder of one operating point's numbers (bpp, detections, provenance)."""
    return Path(results_dir) / codec / setting


def dets_file(results_dir, codec, setting, tag):
    """Detections of detector `tag` on one operating point."""
    return setting_dir(results_dir, codec, setting) / f"dets_{tag}.json"


def posix(path):
    """A path as a forward-slash string, for manifests and ground-truth files."""
    return Path(path).as_posix()
