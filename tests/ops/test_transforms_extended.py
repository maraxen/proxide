
"""Extended tests for proxide.ops.transforms to increase coverage."""

import unittest
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from absl.testing import parameterized

from proxide.chem import residues as residue_constants
from proxide.core.containers import Protein
from proxide.ops import transforms


class TestTransformsExtended(parameterized.TestCase):
    
    def setUp(self):
        super().setUp()
        self.key = jax.random.PRNGKey(0)
        
        # Create a dummy protein tuple
        self.n_res = 10
        self.protein_tuple = Protein(
            coordinates=np.zeros((self.n_res, 5, 3)),
            aatype=np.zeros((self.n_res,), dtype=np.int32),
            one_hot_sequence=np.eye(21)[np.zeros(self.n_res, dtype=np.int32)],  # Required field
            mask=np.ones((self.n_res,)),  # Required field
            atom_mask=np.ones((self.n_res, 5)),
            residue_index=np.arange(self.n_res),
            chain_index=np.zeros((self.n_res,), dtype=np.int32),
            full_coordinates=np.zeros((self.n_res, 37, 3)),
            dihedrals=None,
            mapping=None,
            charges=None,
            radii=None,
            sigmas=None,
            epsilons=None,
            physics_features=None,
            bonds=None,
            bond_params=None,
            angles=None,
            angle_params=None,
            backbone_indices=None,
            exclusion_mask=None,
        )

    def test_truncate_protein_none(self):
        """Test no truncation."""
        p = transforms.truncate_protein(self.protein_tuple, max_length=None)
        self.assertEqual(p.coordinates.shape[0], self.n_res)
        
        p = transforms.truncate_protein(self.protein_tuple, max_length=5, strategy="none")
        self.assertEqual(p.coordinates.shape[0], self.n_res)

    def test_truncate_protein_short(self):
        """Test truncation when protein is shorter than max_length."""
        p = transforms.truncate_protein(self.protein_tuple, max_length=20, strategy="center_crop")
        self.assertEqual(p.coordinates.shape[0], self.n_res)

    def test_truncate_protein_center_crop(self):
        """Test center crop truncation."""
        max_len = 4
        p = transforms.truncate_protein(self.protein_tuple, max_length=max_len, strategy="center_crop")
        self.assertEqual(p.coordinates.shape[0], max_len)
        
        # Check indices to verify center crop
        # 10 residues: 0 1 2 3 4 5 6 7 8 9
        # Center crop 4: start = (10 - 4) // 2 = 3. End = 7.
        # Indices: 3, 4, 5, 6
        np.testing.assert_array_equal(p.residue_index, np.arange(3, 7))

    def test_truncate_protein_random_crop(self):
        """Test random crop truncation."""
        max_len = 4
        with mock.patch("numpy.random.default_rng") as mock_rng:
            mock_gen = mock.Mock()
            mock_gen.integers.return_value = 2
            mock_rng.return_value = mock_gen
            
            p = transforms.truncate_protein(self.protein_tuple, max_length=max_len, strategy="random_crop")
            self.assertEqual(p.coordinates.shape[0], max_len)
            np.testing.assert_array_equal(p.residue_index, np.arange(2, 6))

    def test_truncate_protein_invalid_strategy(self):
        """Test invalid truncation strategy."""
        with self.assertRaisesRegex(ValueError, "Unknown truncation strategy"):
            transforms.truncate_protein(self.protein_tuple, max_length=5, strategy="invalid")

    def test_concatenate_proteins_for_inter_mode(self):
        """Test concatenation of proteins for inter-chain mode."""
        p1 = self.protein_tuple.replace(
            coordinates=np.zeros((5, 5, 3)),
            chain_index=np.zeros((5,), dtype=np.int32), # Chain 0
            residue_index=np.arange(5)
        )
        p2 = self.protein_tuple.replace(
            coordinates=np.zeros((3, 5, 3)),
            chain_index=np.ones((3,), dtype=np.int32), # Chain 1
            residue_index=np.arange(3)
        )
        
        # Mock tree_map to handle Protein -> Protein conversion implicitly done in function
        # The function converts Protein to Protein using Protein.from_tuple
        # We need to ensure Protein class works or mock it. 
        # Since we import real Protein, it should work.
        
        concatenated = transforms.concatenate_proteins_for_inter_mode([p1, p2])
        
        # Check shapes (batch dim added)
        self.assertEqual(concatenated.coordinates.shape, (1, 8, 5, 3))
        
        # Check chain remapping
        # p1: 0,0,0,0,0
        # p2: 1,1,1 (offset by max(p1)+1 = 1) -> 1+1 = 2? No.
        # Logic: remapped_chains = original_chains + chain_offset
        # p1: offset 0. chains [0...]. max=0. next offset = 1.
        # p2: offset 1. chains [1...]. remapped = 1+1 = 2.
        # Result: 0,0,0,0,0, 2,2,2
        expected_chains = np.concatenate([np.zeros(5), np.full(3, 2)])
        np.testing.assert_array_equal(concatenated.chain_index[0], expected_chains)
        
        # Check mapping (structure index)
        expected_mapping = np.concatenate([np.zeros(5), np.ones(3)])
        np.testing.assert_array_equal(concatenated.mapping[0], expected_mapping)

    def test_concatenate_proteins_empty(self):
        """Test concatenation with empty list."""
        with self.assertRaisesRegex(ValueError, "Cannot concatenate an empty list"):
            transforms.concatenate_proteins_for_inter_mode([])

    def test_validate_and_flatten_elements(self):
        """Test validation and flattening."""
        elements = [self.protein_tuple, [self.protein_tuple]]
        flattened = transforms._validate_and_flatten_elements(elements)
        self.assertEqual(len(flattened), 2)
        self.assertIsInstance(flattened[0], Protein)
        self.assertIsInstance(flattened[1], Protein)

    @mock.patch("proxide.ops.transforms.compute_electrostatic_node_features")
    def test_apply_electrostatics(self, mock_compute):
        """Test electrostatic feature application."""
        mock_compute.return_value = np.zeros((self.n_res, 5))
        
        elements = [self.protein_tuple]
        updated = transforms._apply_electrostatics_if_needed(
            elements, use_electrostatics=True, estat_noise=0.1
        )
        
        self.assertEqual(len(updated), 1)
        self.assertIsNotNone(updated[0].physics_features)
        mock_compute.assert_called_once()
        
        # Check noise passing
        args, kwargs = mock_compute.call_args
        self.assertEqual(kwargs["noise_scale"], 0.1)

    def test_apply_md_parameterization(self):
        """Test MD parameterization raises NotImplementedError."""
        elements = [self.protein_tuple]
        with self.assertRaisesRegex(NotImplementedError, "no longer supported"):
            transforms._apply_md_parameterization(elements, use_md=True)

    def test_pad_protein(self):
        """Test protein padding."""
        # Create a protein with known length
        p = self.protein_tuple # Length 10
        
        # Pad to 15
        padded = transforms._pad_protein(p, max_len=15)
        
        self.assertEqual(padded.coordinates.shape[0], 15)
        # Check padding values (0)
        self.assertTrue(np.all(padded.coordinates[10:] == 0))
        
        # Check mask padding (should be 0)
        # Original mask was ones
        self.assertTrue(np.all(padded.mask[:10] == 1))
        self.assertTrue(np.all(padded.mask[10:] == 0))

    def test_pad_protein_md_fields(self):
        """Test padding of MD fields."""
        # Create protein with MD fields
        p = self.protein_tuple
        p = p.replace(
            bonds=np.zeros((5, 2)),
            angles=np.zeros((5, 3)),
            charges=np.zeros((20,)), # Atoms
            exclusion_mask=np.zeros((20, 20))
        )
        
        md_dims = {
            "max_bonds": 10,
            "max_angles": 10,
            "max_atoms": 30
        }
        
        padded = transforms._pad_protein(p, max_len=15, md_dims=md_dims)
        
        self.assertEqual(padded.bonds.shape[0], 10)
        self.assertEqual(padded.angles.shape[0], 10)
        # Charges are not padded in _pad_protein unless full_coordinates match
        # But here charges (20) != protein_len (10) != full_coords_len (10 * 37 = 370)
        # So charges won't be padded by standard pad_fn.
        # And _pad_protein doesn't manually pad charges yet (based on my reading of the code)
        # Wait, let's re-read code in _pad_protein:
        # It manually pads bonds, angles.
        # It has a comment about Atoms (charges, sigmas, epsilons).
        # It says "We should ensure full_coordinates is set or handle atoms padding."
        # But it doesn't seem to implement manual padding for charges?
        # Let's check the code I read earlier.
        # It has `if padded_protein.md_exclusion_mask is not None:` block.
        # But no explicit block for `charges`.
        # So charges might NOT be padded if they don't match full_coords_len.
        # However, exclusion mask IS padded.
        
        self.assertEqual(padded.exclusion_mask.shape, (30, 30))

    @mock.patch("proxide.ops.transforms._apply_md_parameterization")
    def test_pad_and_collate_proteins(self, mock_md_param):
        """Test batching and padding."""
        mock_md_param.side_effect = lambda elements, **kwargs: elements
        
        p1 = self.protein_tuple # Len 10
        p2 = self.protein_tuple.replace(
            coordinates=np.zeros((5, 5, 3)),
            aatype=np.zeros((5,), dtype=np.int32),
            one_hot_sequence=np.eye(21)[np.zeros(5, dtype=np.int32)],
            mask=np.ones((5,)),
            atom_mask=np.ones((5, 5)),
            residue_index=np.arange(5),
            chain_index=np.zeros((5,), dtype=np.int32),
            full_coordinates=np.zeros((5, 37, 3)),
        ) # Len 5
        
        batch = transforms.pad_and_collate_proteins([p1, p2], max_length=12)
        
        self.assertEqual(batch.coordinates.shape, (2, 12, 5, 3))
        # Check padding
        # p1 (10) -> padded to 12.
        # p2 (5) -> padded to 12.
        
        self.assertIsNotNone(batch.mask)
        self.assertTrue(np.all(batch.mask[0, :10] == 1))
        self.assertTrue(np.all(batch.mask[0, 10:] == 0))
        
        self.assertTrue(np.all(batch.mask[1, :5] == 1))
        self.assertTrue(np.all(batch.mask[1, 5:] == 0))

if __name__ == "__main__":
    unittest.main()


class TestBFactorOccupancyThroughPadAndStack:
  """Debt #2367 review: B-factor and occupancy follow truncate, pad and stack."""

  PDB = "tests/data/5awl.pdb"

  def _atom37(self):
    from proxide import CoordFormat, OutputSpec, parse_structure

    return parse_structure(self.PDB, OutputSpec(coord_format=CoordFormat.Atom37))

  def test_truncate_crops_b_factor_and_occupancy_with_coordinates(self) -> None:
    protein = self._atom37()
    cropped = transforms.truncate_protein(protein, 5, "center_crop")
    assert np.shape(cropped.b_factors) == (5, 37)
    assert np.shape(cropped.occupancies) == (5, 37)
    np.testing.assert_array_equal(
      np.asarray(cropped.b_factors), np.asarray(protein.b_factors)[2:7]
    )

  def test_pad_and_collate_pads_b_factor_and_occupancy_like_coordinates(self) -> None:
    protein = self._atom37()
    short = transforms.truncate_protein(protein, 5, "center_crop")
    batch = transforms.pad_and_collate_proteins([protein, short], max_length=12)
    assert np.shape(batch.coordinates) == (2, 12, 37, 3)
    assert np.shape(batch.b_factors) == (2, 12, 37)
    assert np.shape(batch.occupancies) == (2, 12, 37)
    np.testing.assert_array_equal(
      np.asarray(batch.b_factors)[0, :10], np.asarray(protein.b_factors)
    )
    np.testing.assert_array_equal(
      np.asarray(batch.b_factors)[1, :5], np.asarray(short.b_factors)
    )
    assert np.all(np.asarray(batch.b_factors)[1, 5:] == 0.0)

  def test_single_protein_stack_has_matching_b_factor_shape(self) -> None:
    protein = self._atom37()
    batch = transforms.pad_and_collate_proteins([protein], max_length=12)
    assert np.shape(batch.coordinates) == (1, 12, 37, 3)
    assert np.shape(batch.b_factors) == (1, 12, 37)

  def test_mixed_presence_across_a_batch_warns_once_and_drops_the_field(self) -> None:
    protein = self._atom37()
    bare = protein.replace(b_factors=None, occupancies=None)
    with pytest.warns(UserWarning, match=r"b_factors is missing on 1 of 2 proteins") as record:
      batch = transforms.pad_and_collate_proteins([protein, bare], max_length=12)
    # One warning per stack call, naming both fields.
    assert len([w for w in record if issubclass(w.category, UserWarning)]) == 1
    assert "occupancies is missing on 1 of 2 proteins" in str(record[0].message)
    assert batch.b_factors is None and batch.occupancies is None
    # The rest of the batch still stacks.
    assert np.shape(batch.coordinates) == (2, 12, 37, 3)

  def test_absent_everywhere_stays_none(self) -> None:
    protein = self._atom37().replace(b_factors=None, occupancies=None)
    batch = transforms.pad_and_collate_proteins([protein, protein])
    assert batch.b_factors is None and batch.occupancies is None


class TestInterModeConcatScalarAndFormats:
  """#2921: inter-mode concatenation across Atom37/Atom14/Full and 0-d/scalar/metadata leaves."""

  PDB = "tests/data/5awl.pdb"

  def test_concatenate_5awl_across_formats(self) -> None:
    from proxide import CoordFormat, OutputSpec, parse_structure

    for fmt in (CoordFormat.Atom37, CoordFormat.Atom14, CoordFormat.Full):
      protein = parse_structure(self.PDB, OutputSpec(coord_format=fmt), use_jax=False)
      out = transforms.concatenate_proteins_for_inter_mode([protein, protein])
      expected_len = protein.coordinates.shape[0] * 2
      assert out.coordinates.shape[0] == 1
      assert out.coordinates.shape[1] == expected_len
      assert out.mapping.shape == (1, expected_len)
      assert out.format == protein.format
      assert out.source == protein.source
      assert out.numbering == "auth"

  def test_concatenate_handles_zero_d_scalar_and_metadata_leaves(self) -> None:
    from proxide import CoordFormat, OutputSpec, parse_structure

    protein = parse_structure(self.PDB, OutputSpec(coord_format=CoordFormat.Atom37), use_jax=False)
    # 0-d array and Python scalar leaves, plus static pytree_node=False metadata (coulomb14scale).
    p1 = protein.replace(
      charges=np.array(1.5, dtype=np.float32),
      gbsa_scales=42,
      coulomb14scale=0.8333,
      lj14scale=0.5,
      numbering="auth",
    )
    p2 = protein.replace(
      charges=np.array(1.5, dtype=np.float32),
      gbsa_scales=42,
      coulomb14scale=0.8333,
      lj14scale=0.5,
      numbering="auth",
    )
    agreed = transforms.concatenate_proteins_for_inter_mode([p1, p2])
    assert agreed.coordinates.shape == (1, 20, 37, 3)
    assert np.asarray(agreed.charges).ndim == 0 and float(agreed.charges) == pytest.approx(1.5)
    assert agreed.gbsa_scales == 42
    assert agreed.coulomb14scale == pytest.approx(0.8333)
    assert agreed.numbering == "auth"

    # Disagreeing scalars/metadata and empty lists collapse cleanly to None without crashing.
    p3 = protein.replace(
      charges=np.array(2.0, dtype=np.float32),
      gbsa_scales=99,
      coulomb14scale=0.8333,
      numbering="label",
      atom_types=[],
    )
    mixed = transforms.concatenate_proteins_for_inter_mode([p1, p3])
    assert mixed.coordinates.shape == (1, 20, 37, 3)
    assert mixed.charges is None
    assert mixed.gbsa_scales is None
    # Agreeing 1-4 scales are kept; disagreeing ones raise (debt 4511), they are not None.
    assert mixed.coulomb14scale == pytest.approx(0.8333)
    with pytest.raises(ValueError, match="coulomb14scale"):
      transforms.concatenate_proteins_for_inter_mode([p1, p3.replace(coulomb14scale=1.0)])
    assert mixed.numbering is None
    assert mixed.atom_types is None

  def test_concatenate_rejects_multimodel_stack(self) -> None:
    from proxide import CoordFormat, OutputSpec, parse_structure

    stack = parse_structure("tests/data/1uao.pdb", OutputSpec(coord_format=CoordFormat.Atom37))
    with pytest.raises(ValueError, match="models; select one first"):
      transforms.concatenate_proteins_for_inter_mode([stack, stack])

  def test_concatenate_empty_vs_nonempty_atom_types_and_zero_residue_full(self, tmp_path) -> None:
    """#2921: empty-vs-nonempty string lists and 0-residue Full structures concatenate cleanly."""
    from proxide import CoordFormat, OutputSpec, parse_structure

    protein = parse_structure(self.PDB, OutputSpec(coord_format=CoordFormat.Atom37), use_jax=False)
    p_empty = protein.replace(atom_types=[])
    p_nonempty = protein.replace(atom_types=["C"] * 10)
    with pytest.warns(UserWarning, match="atom_types cannot be concatenated"):
      out_types = transforms.concatenate_proteins_for_inter_mode([p_empty, p_nonempty])
    assert out_types.atom_types is None

    lig_pdb = tmp_path / "pure_lig.pdb"
    lig_pdb.write_text(
      "HETATM    1  C1  LIG B 201      10.000   0.000   0.000  1.00 20.00           C\n"
      "HETATM    2  C2  LIG B 201      11.500   0.000   0.000  1.00 20.00           C\n"
      "END\n"
    )
    lig_full = parse_structure(lig_pdb, OutputSpec(coord_format=CoordFormat.Full), use_jax=False)
    assert np.asarray(lig_full.chain_index).shape == (0,)
    out_lig = transforms.concatenate_proteins_for_inter_mode([lig_full, lig_full])
    assert out_lig.coordinates.shape == (1, 4, 3)
    assert out_lig.chain_index.shape == (1, 0)
    assert out_lig.chain_ids == []
