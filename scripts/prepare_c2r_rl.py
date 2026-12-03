"""Convert raw C2R annotations and an explicit validation split to EasyR1 JSONL."""

import argparse
import json
import tempfile
from pathlib import Path

import ijson


def convert(annotations, validation_tokens, destination):
    held_out = set(validation_tokens.read_text().split())
    if not held_out or destination.exists():
        raise ValueError("Provide nonempty validation tokens and a new output directory.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    seen_val = set()
    train_count = 0
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        folder = Path(tmp) / "data"
        folder.mkdir()
        with annotations.open("rb") as src, (folder / "train.jsonl").open("w") as train, (folder / "test.jsonl").open("w") as val:
            for row in ijson.items(src, "item"):
                token = row["id"]
                prompt = next(turn["value"] for turn in row["conversations"] if turn["from"] == "human")
                images = row["image"]
                example = {"problem": prompt, "images": [images] if isinstance(images, str) else images,
                           "answer": {"token": token, "gt": []}}
                if token in held_out:
                    target = val
                    seen_val.add(token)
                else:
                    target = train
                    train_count += 1
                target.write(json.dumps(example, ensure_ascii=False) + "\n")
        if seen_val != held_out or not train_count:
            raise ValueError("The requested split contains missing validation scenes or no training examples.")
        folder.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("annotations", type=Path)
    parser.add_argument("validation_tokens", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    convert(args.annotations, args.validation_tokens, args.output_dir)
