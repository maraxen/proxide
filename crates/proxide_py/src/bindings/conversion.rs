use numpy::{PyArray1, PyArrayMethods};
use proxide_rs::formatters::atom14::FormattedAtom14;
use proxide_rs::formatters::atom37::FormattedAtom37;
use proxide_rs::formatters::backbone::FormattedBackbone;
use proxide_rs::formatters::cache::CachedStructure;
use proxide_rs::formatters::full::FormattedFull;
use proxide_rs::structure::RawAtomData;
use pyo3::prelude::*;
use pyo3::types::PyDict;

pub trait ToPyDict {
    fn to_py_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>>;
}

impl ToPyDict for RawAtomData {
    fn to_py_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new_bound(py);

        let coords_arr = PyArray1::from_slice_bound(py, &self.coords);
        let reshaped = coords_arr.reshape((self.num_atoms, 3)).map_err(|e| {
            PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                "Failed to reshape coords: {}",
                e
            ))
        })?;

        dict.set_item("num_atoms", self.num_atoms)?;
        dict.set_item("coords", reshaped.clone())?;
        dict.set_item("coordinates", reshaped)?;

        dict.set_item("atom_names", self.atom_names.clone())?;
        dict.set_item("elements", self.elements.clone())?;
        dict.set_item("res_names", self.res_names.clone())?;
        dict.set_item("res_ids", self.res_ids.clone())?;
        dict.set_item("residue_index", self.res_ids.clone())?;
        dict.set_item("chain_ids", self.chain_ids.clone())?;
        dict.set_item("b_factors", self.b_factors.clone())?;
        dict.set_item("occupancy", self.occupancy.clone())?;
        dict.set_item("occupancies", self.occupancy.clone())?;
        dict.set_item("is_hetatm", self.is_hetatm.clone())?;
        dict.set_item("hetero", self.is_hetatm.clone())?;
        dict.set_item("ter_before", self.ter_before.clone())?;
        dict.set_item("serial_numbers", self.serial_numbers.clone())?;
        dict.set_item(
            "alt_locs",
            self.alt_locs
                .iter()
                .map(|c| c.to_string())
                .collect::<Vec<String>>(),
        )?;
        dict.set_item(
            "insertion_codes",
            self.insertion_codes
                .iter()
                .map(|c| c.to_string())
                .collect::<Vec<String>>(),
        )?;

        if let Some(ref charges) = self.charges {
            dict.set_item("charges", charges.clone())?;
        }
        if let Some(ref radii) = self.radii {
            dict.set_item("radii", radii.clone())?;
        }

        Ok(dict)
    }
}

impl ToPyDict for CachedStructure {
    fn to_py_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new_bound(py);
        dict.set_item(
            "coordinates",
            PyArray1::from_slice_bound(py, &self.coordinates),
        )?;
        dict.set_item("atom_mask", PyArray1::from_slice_bound(py, &self.atom_mask))?;
        dict.set_item("aatype", PyArray1::from_slice_bound(py, &self.aatype))?;
        dict.set_item(
            "residue_index",
            PyArray1::from_slice_bound(py, &self.residue_index),
        )?;
        dict.set_item(
            "chain_index",
            PyArray1::from_slice_bound(py, &self.chain_index),
        )?;

        if let Some(ref names) = self.atom_names {
            dict.set_item("atom_names", names.clone())?;
        }
        if let Some(shape) = self.coord_shape {
            dict.set_item("coord_shape", shape)?;
        }
        if let Some(ref ids) = self.unique_chain_ids {
            dict.set_item("unique_chain_ids", ids.clone())?;
        }
        if let Some(ref names) = self.residue_names {
            dict.set_item("residue_names", names.clone())?;
        }
        if let Some(ref codes) = self.insertion_codes {
            dict.set_item("insertion_codes", codes.clone())?;
        }
        if let Some(ref b) = self.b_factors {
            dict.set_item("b_factors", PyArray1::from_slice_bound(py, b))?;
        }
        if let Some(ref occ) = self.occupancies {
            dict.set_item("occupancies", PyArray1::from_slice_bound(py, occ))?;
        }
        if let Some(ref unk) = self.unk_residues {
            dict.set_item("unk_residues", unk.clone())?;
        }
        if let Some(ref per_atom) = self.full_per_atom {
            dict.set_item("atom_residue_ids", per_atom.atom_residue_ids.clone())?;
            dict.set_item("atom_residue_rows", per_atom.atom_residue_rows.clone())?;
            dict.set_item("elements", per_atom.elements.clone())?;
            dict.set_item("res_names", per_atom.res_names.clone())?;
            dict.set_item("atom_chain_ids", per_atom.atom_chain_ids.clone())?;
            dict.set_item("insertion_codes", per_atom.insertion_codes.clone())?;
            dict.set_item("hetero", per_atom.hetero.clone())?;
        }

        dict.set_item(
            "residue_file_rank",
            self.residue_file_rank
                .as_ref()
                .map(|v| PyArray1::from_slice_bound(py, v)),
        )?;
        Ok(dict)
    }
}

impl ToPyDict for FormattedAtom37 {
    fn to_py_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new_bound(py);
        dict.set_item("residue_names", &self.residue_names)?;
        dict.set_item("insertion_codes", &self.insertion_codes)?;
        dict.set_item(
            "coordinates",
            PyArray1::from_slice_bound(py, &self.coordinates),
        )?;
        dict.set_item("atom_mask", PyArray1::from_slice_bound(py, &self.atom_mask))?;
        dict.set_item("aatype", PyArray1::from_slice_bound(py, &self.aatype))?;
        dict.set_item(
            "residue_index",
            PyArray1::from_slice_bound(py, &self.residue_index),
        )?;
        dict.set_item(
            "chain_index",
            PyArray1::from_slice_bound(py, &self.chain_index),
        )?;
        dict.set_item("b_factors", PyArray1::from_slice_bound(py, &self.b_factors))?;
        dict.set_item(
            "occupancies",
            PyArray1::from_slice_bound(py, &self.occupancies),
        )?;
        dict.set_item("unk_residues", &self.unk_residues)?;
        dict.set_item(
            "residue_file_rank",
            self.residue_file_rank
                .as_ref()
                .map(|v| PyArray1::from_slice_bound(py, v)),
        )?;
        Ok(dict)
    }
}

impl ToPyDict for FormattedAtom14 {
    fn to_py_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new_bound(py);
        dict.set_item(
            "coordinates",
            PyArray1::from_slice_bound(py, &self.coordinates),
        )?;
        dict.set_item("atom_mask", PyArray1::from_slice_bound(py, &self.atom_mask))?;
        dict.set_item("aatype", PyArray1::from_slice_bound(py, &self.aatype))?;
        dict.set_item(
            "residue_index",
            PyArray1::from_slice_bound(py, &self.residue_index),
        )?;
        dict.set_item(
            "chain_index",
            PyArray1::from_slice_bound(py, &self.chain_index),
        )?;
        dict.set_item("unplaced_residues", &self.unplaced_residues)?;
        dict.set_item("residue_names", &self.residue_names)?;
        dict.set_item("insertion_codes", &self.insertion_codes)?;
        dict.set_item("b_factors", PyArray1::from_slice_bound(py, &self.b_factors))?;
        dict.set_item(
            "occupancies",
            PyArray1::from_slice_bound(py, &self.occupancies),
        )?;

        dict.set_item(
            "residue_file_rank",
            self.residue_file_rank
                .as_ref()
                .map(|v| PyArray1::from_slice_bound(py, v)),
        )?;
        Ok(dict)
    }
}

impl ToPyDict for FormattedBackbone {
    fn to_py_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new_bound(py);
        dict.set_item(
            "coordinates",
            PyArray1::from_slice_bound(py, &self.coordinates),
        )?;
        dict.set_item("atom_mask", PyArray1::from_slice_bound(py, &self.atom_mask))?;
        dict.set_item("aatype", PyArray1::from_slice_bound(py, &self.aatype))?;
        dict.set_item(
            "residue_index",
            PyArray1::from_slice_bound(py, &self.residue_index),
        )?;
        dict.set_item(
            "chain_index",
            PyArray1::from_slice_bound(py, &self.chain_index),
        )?;
        dict.set_item(
            "residue_file_rank",
            self.residue_file_rank
                .as_ref()
                .map(|v| PyArray1::from_slice_bound(py, v)),
        )?;
        Ok(dict)
    }
}

impl ToPyDict for FormattedFull {
    fn to_py_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new_bound(py);
        dict.set_item(
            "coordinates",
            PyArray1::from_slice_bound(py, &self.coordinates),
        )?;
        dict.set_item("atom_mask", PyArray1::from_slice_bound(py, &self.atom_mask))?;
        dict.set_item("aatype", PyArray1::from_slice_bound(py, &self.aatype))?;
        dict.set_item(
            "residue_index",
            PyArray1::from_slice_bound(py, &self.residue_index),
        )?;
        dict.set_item(
            "chain_index",
            PyArray1::from_slice_bound(py, &self.chain_index),
        )?;
        dict.set_item("atom_names", self.atom_names.clone())?;
        dict.set_item("atom_residue_ids", self.atom_residue_ids.clone())?;
        dict.set_item("atom_residue_rows", self.atom_residue_rows.clone())?;
        dict.set_item("elements", self.elements.clone())?;
        dict.set_item("res_names", self.res_names.clone())?;
        dict.set_item("atom_chain_ids", self.atom_chain_ids.clone())?;
        dict.set_item("insertion_codes", self.insertion_codes.clone())?;
        // `None` (no record-type flag) reaches Python as a None value.
        dict.set_item("hetero", self.hetero.clone())?;
        dict.set_item("coord_shape", self.coord_shape)?;
        dict.set_item("b_factors", PyArray1::from_slice_bound(py, &self.b_factors))?;
        dict.set_item(
            "occupancies",
            PyArray1::from_slice_bound(py, &self.occupancies),
        )?;
        dict.set_item(
            "residue_file_rank",
            self.residue_file_rank
                .as_ref()
                .map(|v| PyArray1::from_slice_bound(py, v)),
        )?;
        Ok(dict)
    }
}
