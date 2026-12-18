//! Writing a leaf of an IDS: converting the value given from Python, and scattering it, one value per element, across
//! one or more sliced arrays of structures. This is the reverse of `gather.rs`.
//!
//! The generated `<ids>_paths.rs` tables call [`scatter`] from every leaf's writer. The elements it writes to are selected
//! by [`select_elements`], as the elements a value is read from are.
//!
//! The value has the dimensions a read of the same path would give: one per sliced array of structures, in the order they
//! appear on the path, with the number of elements selected there, followed by the leaf's own dimensions. Those can have
//! any length, so that a write can change an array's length, but every element written to gets an array of the same
//! shape: a read pads arrays of different lengths, and a write cannot tell padding from data, so arrays of different
//! lengths are written one element at a time.

use crate::{IndexSpec, LengthOf, PositionOfName, Selection, Value, select_elements};
use ndarray::{Array1, Array2, Array3, Array4, ArrayD, Axis, Ix1, Ix2, Ix3, Ix4, IxDyn};
use numpy::PyReadonlyArrayDyn;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyFloat, PyInt, PyString};

// ============================================================================
// Values given from Python
// ============================================================================

/// Why a value could not be written.
#[derive(Debug)]
pub enum WriteError {
    /// The path's index selections do not select elements of the IDS: an index is out of range, a name is not found, or a
    /// sliced level is jagged. Raised as `IndexError`, as it is when reading
    Index(String),
    /// The value does not fit the elements selected. Raised as `ValueError`
    Value(String),
}

/// Convert a value given from Python into the [`Value`] which is written to a leaf of the data dictionary type `data_type`,
/// e.g. `"FLT_1D"`.
///
/// The value can be anything numpy makes an array of: a number, a string, a list, or a numpy array. Its shape is checked by
/// [`scatter`], once the elements it is written to are known. An array with no elements is accepted whatever its type, as
/// numpy makes a float array of `[]`. An array is copied once, into standard (C) layout, whatever its layout in numpy.
///
/// # Errors
/// `TypeError` when the value is `None`, or is not of the leaf's kind: numbers for a float, integers for an integer, or
/// strings for a string. `ValueError` when numpy cannot make an array of the value, e.g. nested lists of different lengths,
/// or an integer does not fit in the data dictionary's 32-bit integers
pub fn value_from_python(value: &Bound<'_, PyAny>, data_type: &str) -> PyResult<Value> {
    if value.is_none() {
        return Err(PyTypeError::new_err(
            "`None` cannot be written; to unset a value, write its IMAS empty value: NaN, `EMPTY_INT`, an empty string or an empty array",
        ));
    }

    // A numpy array of the leaf's own type, or a Python `float`, `int` or `str`, is read as it is: these are what `set` is
    // usually given, and what a pickle holds. A `bool` is an `int` to Python, so it goes through numpy, which refuses it below
    if data_type.starts_with("FLT_") {
        if let Ok(floats) = value.extract::<PyReadonlyArrayDyn<'_, f64>>() {
            return Ok(Value::FltNd(floats.as_array().as_standard_layout().into_owned()));
        }
        if let Ok(number) = value.cast::<PyFloat>() {
            return Ok(Value::FltNd(ArrayD::from_elem(IxDyn(&[]), number.value())));
        }
    }
    if data_type.starts_with("INT_") && !value.is_instance_of::<PyBool>() {
        if let Ok(integers) = value.extract::<PyReadonlyArrayDyn<'_, i32>>() {
            return Ok(Value::IntNd(integers.as_array().as_standard_layout().into_owned()));
        }
        if let Ok(integer) = value.cast::<PyInt>() {
            let integer_64: i64 = integer.extract()?;
            let integer_32: i32 =
                i32::try_from(integer_64).map_err(|_| PyValueError::new_err(format!("{integer_64} does not fit in the data dictionary's 32-bit integers")))?;
            return Ok(Value::IntNd(ArrayD::from_elem(IxDyn(&[]), integer_32)));
        }
    }
    if data_type.starts_with("STR_")
        && let Ok(string) = value.cast::<PyString>()
    {
        return Ok(Value::StrNd(ArrayD::from_elem(IxDyn(&[]), string.to_string())));
    }

    let numpy_module: Bound<'_, PyModule> = value.py().import("numpy")?;
    let array: Bound<'_, PyAny> = numpy_module.call_method1("asarray", (value,))?;
    let kind: String = array.getattr("dtype")?.getattr("kind")?.extract()?;
    let size: usize = array.getattr("size")?.extract()?;
    let shape: Vec<usize> = array.getattr("shape")?.extract()?;
    let is_empty: bool = size == 0;

    if data_type.starts_with("FLT_") {
        if !(is_empty || kind == "f" || kind == "i" || kind == "u") {
            return Err(PyTypeError::new_err(format!("a float is written from numbers, not {}", describe_kind(&kind))));
        }
        let floats: PyReadonlyArrayDyn<'_, f64> = numpy_module.call_method1("asarray", (array, "float64"))?.extract()?;
        return Ok(Value::FltNd(floats.as_array().as_standard_layout().into_owned()));
    }

    if data_type.starts_with("INT_") {
        if !(is_empty || kind == "i" || kind == "u") {
            return Err(PyTypeError::new_err(format!(
                "an integer is written from integers, not {}",
                describe_kind(&kind)
            )));
        }
        let integers_64: PyReadonlyArrayDyn<'_, i64> = numpy_module.call_method1("asarray", (array, "int64"))?.extract()?;
        let mut integers: Vec<i32> = Vec::with_capacity(size);
        for integer_64 in integers_64.as_array().iter() {
            let integer: i32 =
                i32::try_from(*integer_64).map_err(|_| PyValueError::new_err(format!("{integer_64} does not fit in the data dictionary's 32-bit integers")))?;
            integers.push(integer);
        }
        let integers: ArrayD<i32> = ArrayD::from_shape_vec(IxDyn(&shape), integers).expect("one integer per element of the array");
        return Ok(Value::IntNd(integers));
    }

    if data_type.starts_with("STR_") {
        if !(is_empty || kind == "U") {
            return Err(PyTypeError::new_err(format!("a string is written from strings, not {}", describe_kind(&kind))));
        }
        let strings: Vec<String> = array.call_method0("ravel")?.call_method0("tolist")?.extract()?;
        let strings: ArrayD<String> = ArrayD::from_shape_vec(IxDyn(&shape), strings).expect("one string per element of the array");
        return Ok(Value::StrNd(strings));
    }

    Err(PyTypeError::new_err(format!("a leaf of type `{data_type}` cannot be written")))
}

/// What a numpy array of the dtype kind `kind` holds, e.g. "floats" for `"f"`, for the errors.
fn describe_kind(kind: &str) -> String {
    match kind {
        "b" => "booleans".to_string(),
        "c" => "complex numbers".to_string(),
        "f" => "floats".to_string(),
        "i" | "u" => "integers".to_string(),
        "O" => "Python objects".to_string(),
        "S" => "bytes".to_string(),
        "U" => "strings".to_string(),
        _ => format!("numpy's `{kind}` kind"),
    }
}

// ============================================================================
// Scattering
// ============================================================================

/// A leaf type which can be written into the IDS, either singly or scattered across sliced arrays of structures.
pub trait Scatterable: Sized {
    /// Split `value` into one value per element written to: exactly one when `gathered_shape` is `None`, as no level is
    /// sliced, otherwise one per element of an array of the shape `gathered_shape`, in path order (the first array of
    /// structures on the path varying slowest).
    ///
    /// # Errors
    /// The value does not have the shape the elements selected and the leaf's own dimensions need
    fn split(value: Value, gathered_shape: Option<&[usize]>) -> Result<Vec<Self>, String>;
}

/// Split `values` into one array per element written to, each with the leaf's own `n_dimensions` dimensions.
///
/// `values` must have one dimension per sliced level, with the number of elements selected there, which `gathered_shape`
/// gives in path order, followed by `n_dimensions` dimensions of any length.
fn split_along_selection<A: Clone>(values: ArrayD<A>, gathered_shape: Option<&[usize]>, n_dimensions: usize) -> Result<Vec<ArrayD<A>>, String> {
    let selected_shape: &[usize] = gathered_shape.unwrap_or(&[]);
    let n_sliced: usize = selected_shape.len();
    let shape: Vec<usize> = values.shape().to_vec();

    let has_the_right_shape: bool = shape.len() == n_sliced + n_dimensions && shape[..n_sliced] == *selected_shape;
    if !has_the_right_shape {
        // The shape the value needs, in Python's notation, with the leaf's own dimensions named, as they can have any length
        let mut needed_dimensions: Vec<String> = Vec::with_capacity(n_sliced + n_dimensions);
        for i_sliced in 0..n_sliced {
            needed_dimensions.push(selected_shape[i_sliced].to_string());
        }
        for i_dimension in 0..n_dimensions {
            needed_dimensions.push(if n_dimensions == 1 {
                "n".to_string()
            } else {
                format!("n_{}", i_dimension + 1)
            });
        }
        let any_length: &str = if n_dimensions > 0 {
            ", with the data's own dimensions of any length"
        } else {
            ""
        };
        return Err(format!(
            "the value has shape {}, but it needs shape {}: one dimension for each sliced array of structures, of the number of \
             elements selected, then the data's own {n_dimensions} dimension(s){any_length}",
            python_shape(&shape),
            python_tuple(&needed_dimensions)
        ));
    }

    // With no sliced level, the value is the one element's, as it is
    if n_sliced == 0 {
        return Ok(vec![values]);
    }

    let mut n_elements: usize = 1;
    for i_sliced in 0..n_sliced {
        n_elements *= selected_shape[i_sliced];
    }
    let mut by_element_shape: Vec<usize> = Vec::with_capacity(1 + n_dimensions);
    by_element_shape.push(n_elements);
    by_element_shape.extend_from_slice(&shape[n_sliced..]);
    // One element along the first axis. In standard (C) layout, the path order of the elements, this only relabels the axes, so
    // nothing is copied; a value in any other layout is put into it first
    let values_standard: ArrayD<A> = if values.is_standard_layout() {
        values
    } else {
        values.as_standard_layout().into_owned()
    };
    let by_element: ArrayD<A> = values_standard
        .into_shape_with_order(IxDyn(&by_element_shape))
        .expect("an array in standard layout can take any shape with as many elements");

    let mut element_values: Vec<ArrayD<A>> = Vec::with_capacity(n_elements);
    for i_element in 0..n_elements {
        element_values.push(by_element.index_axis(Axis(0), i_element).to_owned());
    }
    Ok(element_values)
}

/// A shape written as Python writes a tuple, e.g. `(3,)` or `(3, 4)`.
fn python_shape(shape: &[usize]) -> String {
    let mut dimensions: Vec<String> = Vec::with_capacity(shape.len());
    for dimension in shape {
        dimensions.push(dimension.to_string());
    }
    python_tuple(&dimensions)
}

/// Items written as Python writes a tuple, e.g. `(3,)` or `(3, n)`.
fn python_tuple(items: &[String]) -> String {
    if items.len() == 1 {
        return format!("({},)", items[0]);
    }
    format!("({})", items.join(", "))
}

/// `Scatterable` for every leaf type, which differ only in the `Value` they are written from, their number of
/// dimensions, and how one element's array becomes the leaf.
macro_rules! impl_scatterable {
    ($($leaf_type:ty => $value_variant:ident, $n_dimensions:literal, |$element_value:ident| $to_leaf:expr;)*) => {
        $(
            impl Scatterable for $leaf_type {
                fn split(value: Value, gathered_shape: Option<&[usize]>) -> Result<Vec<Self>, String> {
                    let values = match value {
                        Value::$value_variant(values) => values,
                        _ => return Err(format!("`{}` is not written from this kind of value", stringify!($leaf_type))),
                    };
                    let element_values = split_along_selection(values, gathered_shape, $n_dimensions)?;
                    let mut leaf_values: Vec<Self> = Vec::with_capacity(element_values.len());
                    for $element_value in element_values {
                        leaf_values.push($to_leaf);
                    }
                    Ok(leaf_values)
                }
            }
        )*
    };
}

const ONE_VALUE: &str = "an array with no dimensions holds exactly one value";
const RIGHT_RANK: &str = "`split_along_selection` checked the number of dimensions";

impl_scatterable! {
    f64 => FltNd, 0, |element_value| element_value.into_iter().next().expect(ONE_VALUE);
    Array1<f64> => FltNd, 1, |element_value| element_value.into_dimensionality::<Ix1>().expect(RIGHT_RANK);
    Array2<f64> => FltNd, 2, |element_value| element_value.into_dimensionality::<Ix2>().expect(RIGHT_RANK);
    Array3<f64> => FltNd, 3, |element_value| element_value.into_dimensionality::<Ix3>().expect(RIGHT_RANK);
    Array4<f64> => FltNd, 4, |element_value| element_value.into_dimensionality::<Ix4>().expect(RIGHT_RANK);
    i32 => IntNd, 0, |element_value| element_value.into_iter().next().expect(ONE_VALUE);
    Array1<i32> => IntNd, 1, |element_value| element_value.into_dimensionality::<Ix1>().expect(RIGHT_RANK);
    Array2<i32> => IntNd, 2, |element_value| element_value.into_dimensionality::<Ix2>().expect(RIGHT_RANK);
    String => StrNd, 0, |element_value| element_value.into_iter().next().expect(ONE_VALUE);
    Vec<String> => StrNd, 1, |element_value| element_value.into_iter().collect();
}

/// Write a leaf, applying one index selection per array-of-structures level on its path.
///
/// `value` has one dimension per sliced level, with the number of elements selected there, then the leaf's own dimensions,
/// see [`Scatterable::split`]. Each element selected gets its value through `assign`.
///
/// # Errors
/// `WriteError::Index` when the index selections do not select elements of the IDS, see [`select_elements`];
/// `WriteError::Value` when the value does not have the shape they need
pub fn scatter<I, T: Scatterable>(
    ids: &mut I,
    indices: &[IndexSpec],
    n_levels: usize,
    length_of: LengthOf<I>,
    position_of_name: PositionOfName<I>,
    value: Value,
    assign: fn(&mut I, &[usize], T),
) -> Result<(), WriteError> {
    let selection: Selection = select_elements(ids, indices, n_levels, length_of, position_of_name).map_err(WriteError::Index)?;
    let element_values: Vec<T> = T::split(value, selection.gathered_shape.as_deref()).map_err(WriteError::Value)?;

    for (i_element, element_value) in element_values.into_iter().enumerate() {
        assign(ids, &selection.elements[i_element], element_value);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{gather, no_names};
    use imas::dd_base_types::index_of_name;
    use imas::ids::equilibrium::{Equilibrium, EquilibriumConstraints0dIpLike};
    use ndarray::array;

    /// `time_slice` is the only array-of-structures level of most of these tests.
    fn time_slice_lengths(equilibrium: &Equilibrium, level: usize, _at: &[usize]) -> Option<usize> {
        match level {
            0 => Some(equilibrium.time_slice.len()),
            _ => None,
        }
    }

    fn everything() -> IndexSpec {
        IndexSpec::Slice {
            start: None,
            stop: None,
            step: None,
        }
    }

    fn assign_ip(equilibrium: &mut Equilibrium, at: &[usize], ip: f64) {
        equilibrium.time_slice[at[0]].global_quantities.ip = ip;
    }

    fn project_ip(equilibrium: &Equilibrium, at: &[usize]) -> f64 {
        equilibrium.time_slice[at[0]].global_quantities.ip
    }

    fn assign_psi(equilibrium: &mut Equilibrium, at: &[usize], psi: Array1<f64>) {
        equilibrium.time_slice[at[0]].profiles_1d.psi = psi;
    }

    fn write_ip(equilibrium: &mut Equilibrium, index: IndexSpec, ip: ArrayD<f64>) -> Result<(), WriteError> {
        scatter(equilibrium, &[index], 1, time_slice_lengths, no_names, Value::FltNd(ip), assign_ip)
    }

    /// Unwrap a write which should have been refused for its shape, and give the message.
    fn expect_value_error(result: Result<(), WriteError>) -> String {
        match result {
            Err(WriteError::Value(message)) => message,
            Err(WriteError::Index(message)) => panic!("expected a value error, not an index error: {message}"),
            Ok(()) => panic!("expected a value error"),
        }
    }

    /// A value written over a slice goes to the elements in order, and reads back unchanged; one element takes a value with
    /// no dimensions.
    #[test]
    fn a_value_written_over_a_slice_reads_back() {
        let mut equilibrium: Equilibrium = Equilibrium::with_size(3);

        write_ip(&mut equilibrium, everything(), array![1.0e5, 2.0e5, 3.0e5].into_dyn()).expect("one value per time slice");
        write_ip(&mut equilibrium, IndexSpec::One(-1), ArrayD::from_elem(IxDyn(&[]), 4.0e5)).expect("one value for one time slice");

        match gather(&equilibrium, &[everything()], 1, time_slice_lengths, no_names, project_ip).expect("`[:]` should resolve") {
            Value::FltNd(ip) => assert_eq!(ip, array![1.0e5, 2.0e5, 4.0e5].into_dyn()),
            _ => panic!("expected a gathered float array"),
        }
    }

    /// A value with the wrong number of elements, or of dimensions, is refused, naming the shape it needs.
    #[test]
    fn a_value_of_the_wrong_shape_is_refused() {
        let mut equilibrium: Equilibrium = Equilibrium::with_size(3);

        let message: String = expect_value_error(write_ip(&mut equilibrium, everything(), array![1.0, 2.0].into_dyn()));
        assert!(message.contains("has shape (2,), but it needs shape (3,)"), "unexpected message: {message}");

        let message: String = expect_value_error(write_ip(&mut equilibrium, IndexSpec::One(0), array![1.0].into_dyn()));
        assert!(message.contains("has shape (1,), but it needs shape ()"), "unexpected message: {message}");

        // Nothing was written by the refused writes
        assert!(equilibrium.time_slice[0].global_quantities.ip.is_nan());
    }

    /// An array leaf takes an array of any length, so a write can change it, but every element written to over a slice
    /// gets the same length.
    #[test]
    fn an_array_leaf_takes_any_length() {
        let mut equilibrium: Equilibrium = Equilibrium::with_size(2);

        let psi: ArrayD<f64> = array![1.0, 2.0, 3.0].into_dyn();
        scatter(
            &mut equilibrium,
            &[IndexSpec::One(0)],
            1,
            time_slice_lengths,
            no_names,
            Value::FltNd(psi),
            assign_psi,
        )
        .expect("any length");
        assert_eq!(equilibrium.time_slice[0].profiles_1d.psi, array![1.0, 2.0, 3.0]);

        // shape = [n_time, n_psi]
        let psi: ArrayD<f64> = array![[1.0, 2.0], [3.0, 4.0]].into_dyn();
        scatter(
            &mut equilibrium,
            &[everything()],
            1,
            time_slice_lengths,
            no_names,
            Value::FltNd(psi),
            assign_psi,
        )
        .expect("one row per time slice");
        assert_eq!(equilibrium.time_slice[1].profiles_1d.psi, array![3.0, 4.0]);

        let message: String = expect_value_error(scatter(
            &mut equilibrium,
            &[everything()],
            1,
            time_slice_lengths,
            no_names,
            Value::FltNd(array![1.0, 2.0].into_dyn()),
            assign_psi,
        ));
        assert!(message.contains("it needs shape (2, n)"), "unexpected message: {message}");
    }

    /// `time_slice` and the `constraints/pf_current` under each time slice.
    fn time_slice_pf_current_lengths(equilibrium: &Equilibrium, level: usize, at: &[usize]) -> Option<usize> {
        match level {
            0 => Some(equilibrium.time_slice.len()),
            1 => Some(equilibrium.time_slice.get(at[0])?.constraints.pf_current.len()),
            _ => None,
        }
    }

    /// The `constraints/pf_current` elements have a `name`; `time_slice` has none.
    fn time_slice_pf_current_position_of_name(equilibrium: &Equilibrium, level: usize, at: &[usize], name: &str) -> Result<usize, String> {
        match level {
            1 => index_of_name(&equilibrium.time_slice[at[0]].constraints.pf_current, name),
            _ => no_names(equilibrium, level, at, name),
        }
    }

    fn assign_pf_current_measured(equilibrium: &mut Equilibrium, at: &[usize], measured: f64) {
        equilibrium.time_slice[at[0]].constraints.pf_current[at[1]].measured = measured;
    }

    /// A name selects the element with that name under every element above it, wherever it is; one which is not there is
    /// an index error, as it is when reading.
    #[test]
    fn a_name_selects_the_element_written_to() {
        let mut equilibrium: Equilibrium = Equilibrium::with_size(2);
        for i_time in 0..2 {
            equilibrium.time_slice[i_time].constraints.pf_current = vec![EquilibriumConstraints0dIpLike::default(); 2];
            // The coils are in a different order in each time slice
            equilibrium.time_slice[i_time].constraints.pf_current[i_time].name = "BVL".to_string();
            equilibrium.time_slice[i_time].constraints.pf_current[1 - i_time].name = "DIV".to_string();
        }

        scatter(
            &mut equilibrium,
            &[everything(), IndexSpec::Name("DIV".to_string())],
            2,
            time_slice_pf_current_lengths,
            time_slice_pf_current_position_of_name,
            Value::FltNd(array![10.0, 20.0].into_dyn()),
            assign_pf_current_measured,
        )
        .expect("every time slice has one `DIV`");
        assert_eq!(equilibrium.time_slice[0].constraints.pf_current[1].measured, 10.0);
        assert_eq!(equilibrium.time_slice[1].constraints.pf_current[0].measured, 20.0);

        let result: Result<(), WriteError> = scatter(
            &mut equilibrium,
            &[everything(), IndexSpec::Name("SOL".to_string())],
            2,
            time_slice_pf_current_lengths,
            time_slice_pf_current_position_of_name,
            Value::FltNd(array![1.0, 2.0].into_dyn()),
            assign_pf_current_measured,
        );
        match result {
            Err(WriteError::Index(message)) => assert!(message.contains("no element is named `SOL`"), "unexpected message: {message}"),
            _ => panic!("a name which is not there should be an index error"),
        }
    }

    /// Strings are written as numbers are, and a list of strings is one leaf.
    #[test]
    fn strings_are_written() {
        let mut equilibrium: Equilibrium = Equilibrium::with_size(1);
        equilibrium.time_slice[0].constraints.pf_current = vec![EquilibriumConstraints0dIpLike::default(); 3];

        fn assign_name(equilibrium: &mut Equilibrium, at: &[usize], name: String) {
            equilibrium.time_slice[at[0]].constraints.pf_current[at[1]].name = name;
        }

        let names: ArrayD<String> = array!["BVL".to_string(), "DIV".to_string(), "SOL".to_string()].into_dyn();
        scatter(
            &mut equilibrium,
            &[IndexSpec::One(0), everything()],
            2,
            time_slice_pf_current_lengths,
            time_slice_pf_current_position_of_name,
            Value::StrNd(names),
            assign_name,
        )
        .expect("one name per coil");
        assert_eq!(equilibrium.time_slice[0].constraints.pf_current[2].name, "SOL");

        let names: Vec<Vec<String>> = Vec::<String>::split(Value::StrNd(array!["A".to_string(), "B".to_string()].into_dyn()), None).expect("one list");
        assert_eq!(names, vec![vec!["A".to_string(), "B".to_string()]]);
    }
}
