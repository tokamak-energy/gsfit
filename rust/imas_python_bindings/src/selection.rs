//! Which elements of an IDS a path selects: one index selection per array-of-structures level crossed, resolved against
//! the IDS.
//!
//! Reading a leaf, see [`gather`](crate::gather), writing one, see [`scatter`](crate::scatter), and counting, growing or
//! shrinking an array of structures, see [`length_of_array`] and [`edit_list`](crate::edit_list), all select their elements
//! here, so a path picks out the same elements whichever it is given to.

use crate::IndexSpec;

/// The length of one array-of-structures level, given the elements already chosen at
/// the levels above it. Generated per array-of-structures chain.
pub type LengthOf<I> = fn(&I, usize, &[usize]) -> Option<usize>;

/// Used by leaves that sit outside any array of structures.
pub fn no_levels<I>(_ids: &I, _level: usize, _at: &[usize]) -> Option<usize> {
    None
}

/// The position of the element named `name` at one array-of-structures level, given the elements already chosen at
/// the levels above it. Generated per array-of-structures chain which has a level whose elements have a `name`.
pub type PositionOfName<I> = fn(&I, usize, &[usize], &str) -> Result<usize, String>;

/// Used by leaves with no array of structures above them whose elements have a `name`.
///
/// A path is refused as it is built when it indexes such an array by name, so this is only reached if the generated
/// tables disagree with that.
pub fn no_names<I>(_ids: &I, level: usize, _at: &[usize], name: &str) -> Result<usize, String> {
    Err(format!("array-of-structures level {level} has no names, so cannot select `{name}`"))
}

/// The elements which a path's index selections select.
pub struct Selection {
    /// Each selected element's position at every array-of-structures level, in path order, with the elements in path order
    /// too: the first array of structures on the path varying slowest
    pub elements: Vec<Vec<usize>>,
    /// The number of elements selected at each sliced level, in path order. `None` when no level is sliced, so that exactly
    /// one element is selected
    pub gathered_shape: Option<Vec<usize>>,
}

/// Select the elements of `ids` which `indices` pick out, one index selection per array-of-structures level.
///
/// Any number of levels may keep their dimension (be indexed with a slice or a list). A sliced level must select the
/// same number of elements under every element of the levels above it, because otherwise the selection would be
/// jagged; that is refused with an error naming the two elements which disagree.
///
/// A level indexed by name is looked up with `position_of_name` under every element above it, so the element can be at a
/// different position under each.
///
/// # Errors
/// `indices` does not have `n_levels` selections, an index is out of range, a name is not found, or a sliced level is
/// jagged
pub fn select_elements<I>(
    ids: &I,
    indices: &[IndexSpec],
    n_levels: usize,
    length_of: LengthOf<I>,
    position_of_name: PositionOfName<I>,
) -> Result<Selection, String> {
    if indices.len() != n_levels {
        return Err(format!(
            "expected {n_levels} array-of-structures index selection(s) along this path, found {}",
            indices.len()
        ));
    }

    let mut sliced_levels: Vec<usize> = Vec::with_capacity(n_levels);
    for i_level in 0..n_levels {
        if !indices[i_level].is_scalar() {
            sliced_levels.push(i_level);
        }
    }

    // The number of elements each sliced level selected, and the elements above it where that was
    // first seen, so that a jagged level can be reported against it
    let mut selected_lengths: Vec<Option<(usize, Vec<usize>)>> = vec![None; n_levels];
    let mut elements: Vec<Vec<usize>> = Vec::new();
    let mut at: Vec<usize> = Vec::with_capacity(n_levels);
    collect_elements(ids, indices, length_of, position_of_name, &mut at, &mut selected_lengths, &mut elements)?;

    if sliced_levels.is_empty() {
        return Ok(Selection {
            elements,
            gathered_shape: None,
        });
    }

    // A sliced level which was never reached, because a level above it selected nothing, is empty
    let n_sliced: usize = sliced_levels.len();
    let mut gathered_shape: Vec<usize> = Vec::with_capacity(n_sliced);
    for i_sliced in 0..n_sliced {
        let n_selected: usize = match &selected_lengths[sliced_levels[i_sliced]] {
            Some((n_selected, _)) => *n_selected,
            None => 0,
        };
        gathered_shape.push(n_selected);
    }

    Ok(Selection {
        elements,
        gathered_shape: Some(gathered_shape),
    })
}

/// The number of elements of one array of structures.
///
/// `n_levels` is the number of arrays of structures on the path to it, itself included, and `indices` selects one element at
/// each of the `n_levels - 1` above it, by an integer or a name, so that exactly one array is named.
///
/// # Errors
/// `indices` does not have one selection per level above the array, a selection is not one element, an index is out of
/// range, or a name is not found
pub fn length_of_array<I>(
    ids: &I,
    indices: &[IndexSpec],
    n_levels: usize,
    length_of: LengthOf<I>,
    position_of_name: PositionOfName<I>,
) -> Result<usize, String> {
    let n_levels_above: usize = n_levels - 1;
    let selection: Selection = select_elements(ids, indices, n_levels_above, length_of, position_of_name)?;
    if selection.gathered_shape.is_some() {
        return Err("every array of structures above it must be indexed with one integer or one name, so that one array is named".to_string());
    }
    length_of(ids, n_levels_above, &selection.elements[0]).ok_or_else(|| format!("array-of-structures level {n_levels_above} could not be reached"))
}

/// Visit every selected element, depth first in path order, recording its position at every level.
///
/// Levels are resolved per element, because a nested array of structures can have a different
/// length, or hold a named element at a different position, under each element above it. The
/// recursion is one call per level, so its depth is bounded by the number of levels on the path.
fn collect_elements<I>(
    ids: &I,
    indices: &[IndexSpec],
    length_of: LengthOf<I>,
    position_of_name: PositionOfName<I>,
    at: &mut Vec<usize>,
    selected_lengths: &mut [Option<(usize, Vec<usize>)>],
    elements: &mut Vec<Vec<usize>>,
) -> Result<(), String> {
    let i_level: usize = at.len();
    if i_level == indices.len() {
        elements.push(at.clone());
        return Ok(());
    }

    let n_elements: usize = match length_of(ids, i_level, at) {
        Some(n_elements) => n_elements,
        None => return Err(format!("array-of-structures level {i_level} could not be reached")),
    };
    let selected: Vec<usize> = indices[i_level].resolve(n_elements, |name: &str| position_of_name(ids, i_level, at, name))?;
    let n_selected: usize = selected.len();

    if !indices[i_level].is_scalar() {
        match &selected_lengths[i_level] {
            None => selected_lengths[i_level] = Some((n_selected, at.clone())),
            Some((n_selected_first, at_first)) => {
                if n_selected != *n_selected_first {
                    return Err(format!(
                        "array-of-structures level {i_level} selects {n_selected} element(s) under {at:?} \
                         but {n_selected_first} under {at_first:?} (indices in path order), so the selection would be jagged"
                    ));
                }
            }
        }
    }

    for i_selected in 0..n_selected {
        at.push(selected[i_selected]);
        collect_elements(ids, indices, length_of, position_of_name, at, selected_lengths, elements)?;
        at.pop();
    }

    Ok(())
}
