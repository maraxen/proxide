//! Multi-model handling for NMR structures and trajectories
//!
//! Provides utilities to parse and filter multiple models from PDB files.

use proxide_core::structure::RawAtomData;

/// Split a multi-model structure into separate RawAtomData for each model.
/// The input `model_ids` must have the same length as the number of atoms.
pub fn split_by_model(raw: &RawAtomData, model_ids: &[usize]) -> Vec<RawAtomData> {
    if model_ids.len() != raw.num_atoms {
        return vec![raw.clone()];
    }

    // Find unique model IDs (preserving order)
    let mut unique_models: Vec<usize> = Vec::new();
    for &model in model_ids {
        if !unique_models.contains(&model) {
            unique_models.push(model);
        }
    }

    // Create a RawAtomData for each model
    unique_models
        .iter()
        .map(|&target_model| raw.filter_atoms(|i| model_ids[i] == target_model))
        .collect()
}

/// Filter atoms to include only specified models.
/// Returns a new RawAtomData with atoms from the requested models.
pub fn filter_models(raw: &RawAtomData, model_ids: &[usize], keep_models: &[usize]) -> RawAtomData {
    if model_ids.len() != raw.num_atoms {
        return raw.clone();
    }

    raw.filter_atoms(|i| keep_models.contains(&model_ids[i]))
}

#[cfg(test)]
mod tests {
    use super::*;
    use proxide_core::structure::AtomRecord;

    fn create_atom(serial: i32, model: usize) -> AtomRecord {
        AtomRecord {
            serial,
            atom_name: "CA".to_string(),
            alt_loc: ' ',
            res_name: "ALA".to_string(),
            chain_id: "A".to_string(),
            res_seq: serial,
            i_code: ' ',
            x: model as f32 * 10.0,
            y: 0.0,
            z: 0.0,
            occupancy: 1.0,
            temp_factor: 20.0,
            element: "C".to_string(),
            charge: None,
            radius: None,
            is_hetatm: false,
        }
    }

    /// The record-type provenance of `is_hetatm` must survive the per-model split and
    /// the model filter: the Full writer reads it through both (writer spec D1).
    #[test]
    fn test_split_and_filter_keep_hetero_from_records() {
        let mut raw = RawAtomData::new();
        raw.hetero_from_records = true;
        raw.add_atom(create_atom(1, 1));
        raw.add_atom(create_atom(2, 2));
        let model_ids = vec![1, 2];

        let models = split_by_model(&raw, &model_ids);
        assert!(models.iter().all(|m| m.hetero_from_records));

        let filtered = filter_models(&raw, &model_ids, &[2]);
        assert!(filtered.hetero_from_records);
    }

    #[test]
    fn test_split_by_model() {
        let mut raw = RawAtomData::new();
        // Add 2 atoms for model 1, 2 atoms for model 2
        raw.add_atom(create_atom(1, 1));
        raw.add_atom(create_atom(2, 1));
        raw.add_atom(create_atom(3, 2));
        raw.add_atom(create_atom(4, 2));

        let model_ids = vec![1, 1, 2, 2];
        let models = split_by_model(&raw, &model_ids);

        assert_eq!(models.len(), 2);
        assert_eq!(models[0].num_atoms, 2);
        assert_eq!(models[1].num_atoms, 2);
        // Model 1 coords should have x=10.0, Model 2 should have x=20.0
        assert!((models[0].coords[0] - 10.0).abs() < 0.01);
        assert!((models[1].coords[0] - 20.0).abs() < 0.01);
    }

    #[test]
    fn test_filter_models() {
        let mut raw = RawAtomData::new();
        raw.add_atom(create_atom(1, 1));
        raw.add_atom(create_atom(2, 1));
        raw.add_atom(create_atom(3, 2));
        raw.add_atom(create_atom(4, 3));

        let model_ids = vec![1, 1, 2, 3];
        let filtered = filter_models(&raw, &model_ids, &[1, 3]);

        // Should only keep atoms from models 1 and 3
        assert_eq!(filtered.num_atoms, 3);
    }

    #[test]
    fn test_split_and_filter_models_preserve_and_propagate_ter_before() {
        let mut raw = RawAtomData::new();
        raw.add_atom(create_atom(1, 1));
        raw.add_atom_with_ter(create_atom(2, 1), true);
        // Trailing TER at end of model 1 marks atom 3 (first of model 2)
        raw.add_atom_with_ter(create_atom(3, 2), true);
        raw.add_atom(create_atom(4, 3));

        let model_ids = vec![1, 1, 2, 3];
        let models = split_by_model(&raw, &model_ids);
        assert_eq!(models[0].ter_before, vec![false, true]);
        // Model 2 alone has no preceding atom, so its first atom has ter_before = false
        assert_eq!(models[1].ter_before, vec![false]);
        assert_eq!(models[2].ter_before, vec![false]);

        // Filtering out model 2 propagates the TER between model 1 and model 3
        let filtered = filter_models(&raw, &model_ids, &[1, 3]);
        assert_eq!(filtered.ter_before, vec![false, true, true]);
    }
}
