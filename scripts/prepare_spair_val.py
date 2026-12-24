"""Prepare a portable validation-only SPair-71k tree from the official tar.gz.

The archive uses colons in pair JSON filenames (invalid on ordinary Windows
filesystems). Retain original layout IDs and encode the colon only in filenames.
Never extract arbitrary archive paths or load the train/test labels.
"""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile

from visual_debias.spair import portable_annotation_name, pair_annotation

OFFICIAL_SIZE = 226961117
OFFICIAL_VAL_COUNT = 5384


def prepare(archive, output, *, expected_size=OFFICIAL_SIZE,
            expected_count=OFFICIAL_VAL_COUNT):
    archive, output = Path(archive), Path(output)
    if archive.stat().st_size != expected_size:
        raise ValueError("Archive size differs from the expected official release")
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    prefix = "SPair-71k/"
    layout_name = prefix + "Layout/large/val.txt"
    annotation_prefix = prefix + "PairAnnotation/val/"
    images_prefix = prefix + "JPEGImages/"
    seen = set()
    layout = None
    # Read only the validation manifest and matching validation JSON members.
    with tarfile.open(archive, "r|gz") as tar:
        for member in tar:
            name = member.name
            if name == layout_name:
                if not member.isfile() or layout is not None or member.size > 2**20:
                    raise ValueError("Unexpected validation layout member")
                layout = tar.extractfile(member).read()
                p = output / "Layout/large/val.txt"
            elif name.startswith(annotation_prefix) and name.endswith(".json"):
                pair = name[len(annotation_prefix):-5]
                if not member.isfile() or member.size > 2**20 or pair in seen:
                    raise ValueError(f"Unexpected annotation member: {name}")
                seen.add(pair)
                p = output / "PairAnnotation/val" / portable_annotation_name(pair)
            else:
                continue
            p.parent.mkdir(parents=True, exist_ok=True)
            with p.open("xb") as f:
                f.write(layout if name == layout_name else tar.extractfile(member).read())
    if layout is None:
        raise ValueError("Validation layout missing")
    ids = layout.decode("utf-8").splitlines()
    ids = [p.strip() for p in ids if p.strip()]
    if len(ids) != expected_count or len(set(ids)) != len(ids) or set(ids) != seen:
        raise ValueError("Validation layout and annotations do not match")
    requested = {}
    for pair in ids:
        _, paths, *_ = pair_annotation(output, pair)
        for path in paths:
            key = prefix + path.relative_to(output).as_posix()
            requested[key] = path
    # Second pass extracts only JPEGs referenced by the validation manifest.
    with tarfile.open(archive, "r|gz") as tar:
        for member in tar:
            p = requested.get(member.name)
            if p is None:
                continue
            if not member.isfile() or member.size > 50 * 2**20 or p.exists():
                raise ValueError(f"Unexpected image member: {member.name}")
            p.parent.mkdir(parents=True, exist_ok=True)
            with p.open("xb") as f:
                f.write(tar.extractfile(member).read())
    if not all(p.is_file() for p in requested.values()):
        raise ValueError("Missing image files")
    digest = hashlib.sha256()
    with archive.open("rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            digest.update(chunk)
    result = {"split": "val", "archive_bytes": expected_size,
              "archive_sha256": digest.hexdigest(), "pairs": len(ids),
              "images": len(requested), "portable_annotation_names": True}
    with (output / "PREPARED.json").open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.archive, args.output), indent=2))
