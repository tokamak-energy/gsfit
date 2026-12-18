//! Growing and shrinking an array of structures of an IDS: `allocate`, `pop` and `clear`.
//!
//! The generated `<ids>_paths.rs` tables call [`edit_list`] from every array of structures' editor. A path to one array
//! of structures selects one element at every array of structures above it, so that it names exactly one array.

use crate::{IndexSpec, LengthOf, PositionOfName, Selection, WriteError, select_elements};

/// What to do to one array of structures, as asked for from Python.
#[derive(Clone, Copy, Debug)]
pub enum ListEdit {
    /// Make it hold `n_elements` elements, adding empty ones to the end and keeping the elements already there; it
    /// must not hold more already, as allocating never removes elements
    Allocate { n_elements: usize },
    /// Remove one element; the elements after it move down by one
    Pop,
    /// Remove every element
    Clear,
}

/// A [`ListEdit`] resolved against the IDS, so that the element to pop is a position.
#[derive(Clone, Copy, Debug)]
pub enum VecEdit {
    /// Make it hold `n_elements` elements, adding empty ones to the end and keeping the elements already there
    Allocate { n_elements: usize },
    /// Remove the element at `position`
    Remove { position: usize },
    /// Remove every element
    Clear,
}

/// Grow or shrink one array of structures.
///
/// `n_levels` is the number of arrays of structures on the path to it, itself included. To allocate or clear, `indices`
/// selects one element at each of the `n_levels - 1` above it; to pop, it selects one more, the element popped. Each is
/// selected by an integer or a name, so that exactly one array is named. The array is reached, and edited, by `apply`.
///
/// # Errors
/// `WriteError::Index` when `indices` does not have one selection per level above the array, or one more to pop, a
/// selection is not one element, an index is out of range, or a name is not found; `WriteError::Value` when allocating
/// fewer elements than the array holds already
pub fn edit_list<I>(
    ids: &mut I,
    indices: &[IndexSpec],
    n_levels: usize,
    length_of: LengthOf<I>,
    position_of_name: PositionOfName<I>,
    list_edit: ListEdit,
    apply: fn(&mut I, &[usize], VecEdit),
) -> Result<(), WriteError> {
    let n_levels_above: usize = n_levels - 1;
    let n_indices: usize = match list_edit {
        ListEdit::Allocate { .. } | ListEdit::Clear => n_levels_above,
        ListEdit::Pop => n_levels,
    };
    let selection: Selection = select_elements(ids, indices, n_indices, length_of, position_of_name).map_err(WriteError::Index)?;
    if selection.gathered_shape.is_some() {
        return Err(WriteError::Index(
            "every array of structures on the path must be indexed with one integer or one name, so that one array is named".to_string(),
        ));
    }
    let at: &[usize] = &selection.elements[0];

    let vec_edit: VecEdit = match list_edit {
        ListEdit::Allocate { n_elements } => {
            // Allocating never removes elements, so asking for fewer than are there is a mistake, which `pop` and `clear` are for
            let n_elements_now: usize = length_of(ids, n_levels_above, &at[..n_levels_above])
                .ok_or_else(|| WriteError::Index(format!("array-of-structures level {n_levels_above} could not be reached")))?;
            if n_elements_now > n_elements {
                return Err(WriteError::Value(format!(
                    "the array of structures holds {n_elements_now} element(s), more than the {n_elements} asked for; `allocate` never \
                     removes elements, `pop` and `clear` do"
                )));
            }
            VecEdit::Allocate { n_elements }
        }
        ListEdit::Pop => VecEdit::Remove { position: at[n_levels_above] },
        ListEdit::Clear => VecEdit::Clear,
    };
    apply(ids, &at[..n_levels_above], vec_edit);
    Ok(())
}

/// Edit one array of structures; new elements are the structure's default, with every value unset.
///
/// Allocating never shrinks the array, even when it holds more than `n_elements`, which [`edit_list`] refuses before this.
pub fn edit_vec<T: Default>(list: &mut Vec<T>, vec_edit: VecEdit) {
    match vec_edit {
        VecEdit::Allocate { n_elements } => {
            if n_elements > list.len() {
                list.resize_with(n_elements, T::default);
            }
        }
        VecEdit::Remove { position } => {
            list.remove(position);
        }
        VecEdit::Clear => list.clear(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::no_names;
    use imas::dd_base_types::index_of_name;
    use imas::ids::equilibrium::{Equilibrium, EquilibriumConstraints0dIpLike};

    fn time_slice_lengths(equilibrium: &Equilibrium, level: usize, _at: &[usize]) -> Option<usize> {
        match level {
            0 => Some(equilibrium.time_slice.len()),
            _ => None,
        }
    }

    fn edit_time_slice(equilibrium: &mut Equilibrium, _at: &[usize], vec_edit: VecEdit) {
        edit_vec(&mut equilibrium.time_slice, vec_edit);
    }

    /// `time_slice` and the `constraints/pf_current` under each time slice.
    fn time_slice_pf_current_lengths(equilibrium: &Equilibrium, level: usize, at: &[usize]) -> Option<usize> {
        match level {
            0 => Some(equilibrium.time_slice.len()),
            1 => Some(equilibrium.time_slice.get(at[0])?.constraints.pf_current.len()),
            _ => None,
        }
    }

    fn time_slice_pf_current_position_of_name(equilibrium: &Equilibrium, level: usize, at: &[usize], name: &str) -> Result<usize, String> {
        match level {
            1 => index_of_name(&equilibrium.time_slice[at[0]].constraints.pf_current, name),
            _ => no_names(equilibrium, level, at, name),
        }
    }

    fn edit_pf_current(equilibrium: &mut Equilibrium, at: &[usize], vec_edit: VecEdit) {
        edit_vec(&mut equilibrium.time_slice[at[0]].constraints.pf_current, vec_edit);
    }

    fn allocate_time_slices(equilibrium: &mut Equilibrium, n_elements: usize) -> Result<(), WriteError> {
        edit_list(
            equilibrium,
            &[],
            1,
            time_slice_lengths,
            no_names,
            ListEdit::Allocate { n_elements },
            edit_time_slice,
        )
    }

    /// Allocating makes the array hold the number of elements asked for, keeping the elements already there and adding empty
    /// ones after them; asking for as many as are there changes nothing, and asking for fewer is refused.
    #[test]
    fn allocating_keeps_what_is_there() {
        let mut equilibrium: Equilibrium = Equilibrium::with_time(&ndarray::array![0.1, 0.2]);

        allocate_time_slices(&mut equilibrium, 5).expect("the time slices are one array");
        assert_eq!(equilibrium.time_slice.len(), 5);
        assert_eq!(equilibrium.time_slice[1].time, 0.2, "the existing time slices are kept");
        assert!(equilibrium.time_slice[4].time.is_nan(), "a new time slice is empty");

        allocate_time_slices(&mut equilibrium, 5).expect("as many as are there");
        assert_eq!(equilibrium.time_slice.len(), 5, "allocating twice does not add twice");

        match allocate_time_slices(&mut equilibrium, 3) {
            Err(WriteError::Value(message)) => assert!(message.contains("holds 5 element(s), more than the 3"), "unexpected message: {message}"),
            _ => panic!("allocating fewer elements than are there should be a value error"),
        }
        assert_eq!(equilibrium.time_slice.len(), 5, "nothing is removed");
    }

    /// An array inside another is named by selecting one element above it; selecting several is refused.
    #[test]
    fn a_nested_array_is_named_by_one_element_above_it() {
        let mut equilibrium: Equilibrium = Equilibrium::with_size(2);

        edit_list(
            &mut equilibrium,
            &[IndexSpec::One(-1)],
            2,
            time_slice_pf_current_lengths,
            time_slice_pf_current_position_of_name,
            ListEdit::Allocate { n_elements: 2 },
            edit_pf_current,
        )
        .expect("time slice 1's coils are one array");
        assert_eq!(equilibrium.time_slice[1].constraints.pf_current.len(), 2);
        assert!(equilibrium.time_slice[0].constraints.pf_current.is_empty(), "only the array named grows");

        let everything: IndexSpec = IndexSpec::Slice {
            start: None,
            stop: None,
            step: None,
        };
        let result: Result<(), WriteError> = edit_list(
            &mut equilibrium,
            &[everything],
            2,
            time_slice_pf_current_lengths,
            time_slice_pf_current_position_of_name,
            ListEdit::Allocate { n_elements: 1 },
            edit_pf_current,
        );
        assert!(result.is_err(), "every time slice's coils are more than one array");
    }

    /// Popping removes one element, chosen by index or by name, and the elements after it move down; clearing empties the
    /// array.
    #[test]
    fn popping_and_clearing() {
        let mut equilibrium: Equilibrium = Equilibrium::with_size(1);
        equilibrium.time_slice[0].constraints.pf_current = vec![EquilibriumConstraints0dIpLike::default(); 3];
        let pf_names: [&str; 3] = ["BVL", "DIV", "SOL"];
        for i_pf in 0..3 {
            equilibrium.time_slice[0].constraints.pf_current[i_pf].name = pf_names[i_pf].to_string();
        }

        edit_list(
            &mut equilibrium,
            &[IndexSpec::One(0), IndexSpec::Name("DIV".to_string())],
            2,
            time_slice_pf_current_lengths,
            time_slice_pf_current_position_of_name,
            ListEdit::Pop,
            edit_pf_current,
        )
        .expect("time slice 0 has one `DIV`");
        assert_eq!(equilibrium.time_slice[0].constraints.pf_current.len(), 2);
        assert_eq!(
            equilibrium.time_slice[0].constraints.pf_current[1].name, "SOL",
            "the coil after `DIV` moved down"
        );

        let result: Result<(), WriteError> = edit_list(
            &mut equilibrium,
            &[IndexSpec::One(0), IndexSpec::One(5)],
            2,
            time_slice_pf_current_lengths,
            time_slice_pf_current_position_of_name,
            ListEdit::Pop,
            edit_pf_current,
        );
        assert!(result.is_err(), "there is no coil 5 to pop");

        edit_list(
            &mut equilibrium,
            &[IndexSpec::One(0)],
            2,
            time_slice_pf_current_lengths,
            time_slice_pf_current_position_of_name,
            ListEdit::Clear,
            edit_pf_current,
        )
        .expect("time slice 0's coils are one array");
        assert!(equilibrium.time_slice[0].constraints.pf_current.is_empty());
    }
}
