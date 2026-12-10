"""Tests for ArrayRecordDataSource and get_protein_by_id."""

import json
from unittest.mock import patch

import msgpack
import msgpack_numpy as m
import numpy as np
import pytest

from proxide.core.containers import Protein
from proxide.io.streaming.array_record import ArrayRecordDataSource, get_protein_by_id

m.patch()


@pytest.fixture
def mock_index_content():
    return {
        "p1": {"idx": [0], "set": "train"},
        "p2": {"idx": [1], "set": "valid"},
        "p3": {"idx": [2, 3], "set": "train"},
    }


@pytest.fixture
def mock_record_data():
    return {
        "coordinates": np.zeros((10, 37, 3), dtype=np.float32),
        "aatype": np.zeros((10,), dtype=np.int8),
        "atom_mask": np.ones((10, 37), dtype=bool),
        "residue_index": np.arange(10, dtype=np.int32),
        "chain_index": np.zeros((10,), dtype=np.int32),
        "source_file": "test.pqr",
        # Missing full_coordinates, charges, radii, and physics_features to test robustness
    }


def test_array_record_source_splits(tmp_path, mock_index_content, mock_record_data):
    index_path = tmp_path / "index.json"
    index_path.write_text(json.dumps(mock_index_content))

    record_path = tmp_path / "data.array_record"
    record_path.touch()

    with patch("proxide.io.streaming.array_record.ArrayRecordReader") as MockReader:
        mock_reader = MockReader.return_value
        mock_reader.num_records.return_value = 4

        packed_data = msgpack.packb(mock_record_data, use_bin_type=True)
        mock_reader.read.return_value = [packed_data]

        # Test Train Split: p1 (1 record) + p3 (2 records) = 3 records
        ds_train = ArrayRecordDataSource(record_path, index_path, split="train")
        assert len(ds_train) == 3

        # Test Valid Split: p2 (1 record) = 1 record
        ds_valid = ArrayRecordDataSource(record_path, index_path, split="valid")
        assert len(ds_valid) == 1

        # Test Test Split (empty)
        ds_test = ArrayRecordDataSource(record_path, index_path, split="test")
        assert len(ds_test) == 0

        # Test Inference Split Fallback: includes all records in file
        ds_inf = ArrayRecordDataSource(record_path, index_path, split="inference")
        assert len(ds_inf) == 4


def test_array_record_source_missing_index_inference(tmp_path, mock_record_data):
    record_path = tmp_path / "data.array_record"
    record_path.touch()
    index_path = tmp_path / "nonexistent.json"

    with patch("proxide.io.streaming.array_record.ArrayRecordReader") as MockReader:
        mock_reader = MockReader.return_value
        mock_reader.num_records.return_value = 5
        packed_data = msgpack.packb(mock_record_data, use_bin_type=True)
        mock_reader.read.return_value = [packed_data]

        ds = ArrayRecordDataSource(record_path, index_path, split="inference")
        assert len(ds) == 5

        with pytest.raises(FileNotFoundError):
            ArrayRecordDataSource(record_path, index_path, split="train")


def test_array_record_source_robustness(tmp_path, mock_index_content, mock_record_data):
    index_path = tmp_path / "index.json"
    index_path.write_text(json.dumps(mock_index_content))

    record_path = tmp_path / "data.array_record"
    record_path.touch()

    with patch("proxide.io.streaming.array_record.ArrayRecordReader") as MockReader:
        mock_reader = MockReader.return_value
        mock_reader.num_records.return_value = 4
        packed_data = msgpack.packb(mock_record_data, use_bin_type=True)
        mock_reader.read.return_value = [packed_data]

        ds = ArrayRecordDataSource(record_path, index_path, split="train")
        protein = ds[0]

        assert isinstance(protein, Protein)
        # physics_features still defaults to zeros when features=None
        assert protein.physics_features.shape == (10, 5)
        assert np.all(protein.physics_features == 0)

        # In proxide 0.3.1, absent optional atomic fields remain None instead of empty arrays
        assert protein.full_coordinates is None
        assert protein.charges is None
        assert protein.radii is None


def test_get_protein_by_id(tmp_path, mock_index_content, mock_record_data):
    index_path = tmp_path / "index.json"
    index_path.write_text(json.dumps(mock_index_content))

    record_path = tmp_path / "data.array_record"
    record_path.touch()

    with patch("proxide.io.streaming.array_record.ArrayRecordReader") as MockReader:
        mock_reader = MockReader.return_value
        mock_reader.num_records.return_value = 4
        packed_data = msgpack.packb(mock_record_data, use_bin_type=True)
        mock_reader.read.return_value = [packed_data]

        ds_train = ArrayRecordDataSource(record_path, index_path, split="train")

        protein = get_protein_by_id(ds_train, "p1")
        assert isinstance(protein, Protein)
        assert protein.coordinates.shape == (10, 37, 3)

        # p2 belongs to "valid" split, so it is absent from ds_train.index
        assert get_protein_by_id(ds_train, "p2") is None
        assert get_protein_by_id(ds_train, "missing_id") is None
