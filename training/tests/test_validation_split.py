"""Explicit validation must not leak through repeated/normalized training questions."""
import json
import random

import pytest

from training.model.model import split_train_dev


def test_explicit_validation_excludes_every_weighted_copy(tmp_path):
    dev_file = tmp_path / "dev.jsonl"
    dev_file.write_text(json.dumps({"q": "  DÜN   ne oldu? ", "code": "day -1"}) + "\n")
    rows = [("dün ne oldu?", "day -1"), ("DÜN ne oldu?", "day -1")] * 3
    rows += [("yarın ne olacak?", "day 1")] * 2
    train, dev = split_train_dev(rows, random.Random(0), [dev_file])
    assert train == [("yarın ne olacak?", "day 1")] * 2
    assert len(dev) == 1


def test_explicit_validation_rejects_empty_training(tmp_path):
    dev_file = tmp_path / "dev.jsonl"
    dev_file.write_text(json.dumps({"q": "dün", "code": "day -1"}) + "\n")
    with pytest.raises(ValueError, match="non-empty"):
        split_train_dev([("dün", "day -1")], random.Random(0), [dev_file])
