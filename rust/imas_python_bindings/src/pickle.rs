//! Pickling: converting an IDS, or any structure generated as one is, to and from the Python objects which `pickle` stores.
//!
//! The state of a structure is a `dict` of its nodes, keyed by their names in the data dictionary, e.g. `loop`, not Rust's
//! `r#loop`. An array of structures is a `list` holding every element, and a leaf is the Python value it holds: a `float`,
//! `int` or `str`, a `list` of `str`, or a NumPy array. A node holding its IMAS "unset" value (see `dd_base_types.rs`) is left
//! out, and is unset again when the state is read back, so the state holds only what has been set. A structure all of whose
//! nodes are unset is left out too.
//!
//! An IDS, or a structure generated as one is, is pickled by walking its paths, see [`to_pickle_state_through_paths`] and
//! [`from_pickle_state_through_paths`]: each leaf is read and written through its path, as `get` and `set` do, and each array of
//! structures is counted and allocated through its path, so the pickling needs no code of its own for each struct. Its one
//! implementation of `PickleState`, generated at the end of its `<ids>_paths.rs`, calls them.
//!
//! The implementations for the leaves and for `Vec` are here too, for the data the classes hold besides a structure, e.g.
//! `Magnetics.rogowski_coil_gaps`. A class holding a structure pickles it through `__reduce__`, as `PyEquilibrium` does: the
//! state is read back by its static method `_from_pickle_state`.

use crate::{IndexSpec, ListEdit, Node, NodeKind, Value, WriteError, value_from_python};
use imas::dd_base_types::EMPTY_INT;
use ndarray::{Array, Dimension};
use numpy::{Element, PyArray, PyArrayDescr, PyArrayMethods, PyUntypedArray, PyUntypedArrayMethods, ToPyArray};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyFloat, PyInt, PyList, PyString};
use std::any::Any;

/// A structure, or a node of one, which can be pickled: converted to and from the Python object which `pickle` stores.
pub trait PickleState: Sized {
    /// Whether this holds its IMAS "unset" value, in which case it is left out of the state of the structure holding it
    fn is_unset(&self) -> bool;

    /// The Python object holding this, which `pickle` stores
    fn to_pickle_state<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>>;

    /// Read this back from the Python object which `to_pickle_state` made.
    ///
    /// # Errors
    /// When `state` is not what `to_pickle_state` makes, e.g. it was pickled with a different version of the data dictionary
    fn from_pickle_state(state: &Bound<'_, PyAny>) -> Result<Self, PickleStateError>;
}

/// Why a state could not be read back, and where.
///
/// It is made where the state is wrong. Each structure it passes through on its way out puts the node it was reading in front of
/// `path`, which so ends up as the node's whole path, as `Path` prints it, e.g. `time_slice(3)/profiles_2d(0)/psi`.
#[derive(Debug)]
pub struct PickleStateError {
    /// The path of the node whose state is wrong, from the structure being read back; empty when it is that structure's own state
    path: String,
    /// What is wrong with the state, e.g. "should be a `float`, but is a `str`"
    reason: String,
}

impl PickleStateError {
    /// A state which is not of the Python type its node is pickled as, e.g. a `str` for a `float`.
    ///
    /// # Arguments
    /// * `expected` - what the state should be, e.g. "a `float`"
    /// * `state` - the state which was found instead
    pub fn wrong_type(expected: &str, state: &Bound<'_, PyAny>) -> Self {
        let found: String = match state.cast::<PyUntypedArray>() {
            Ok(array) => format!("a {}D NumPy array of `{}`", array.ndim(), array.dtype()),
            Err(_) => match state.get_type().name() {
                Ok(type_name) => format!("a `{type_name}`"),
                Err(_) => "of an unknown type".to_string(),
            },
        };
        Self {
            path: String::new(),
            reason: format!("should be {expected}, but is {found}"),
        }
    }

    /// A name in the state of a structure which is not one of its nodes
    pub fn unknown_node(name: &str) -> Self {
        Self {
            path: name.to_string(),
            reason: "is not a node".to_string(),
        }
    }

    /// Put `name`, the node whose state was being read back, in front of the path
    pub fn in_node(mut self, name: &str) -> Self {
        // An element's index joins its array's name, e.g. `profiles_2d` and `(0)/psi` make `profiles_2d(0)/psi`
        self.path = if self.path.is_empty() {
            name.to_string()
        } else if self.path.starts_with('(') {
            format!("{name}{}", self.path)
        } else {
            format!("{name}/{}", self.path)
        };
        self
    }

    /// Put `(i_element)`, the element of an array whose state was being read back, in front of the path
    pub fn in_element(mut self, i_element: usize) -> Self {
        self.path = if self.path.is_empty() {
            format!("({i_element})")
        } else {
            format!("({i_element})/{}", self.path)
        };
        self
    }

    /// The Python exception, a `ValueError`, for reading back the state of `what`, e.g. "the `equilibrium` IDS"
    pub fn into_py_err(self, what: &str) -> PyErr {
        if self.path.is_empty() {
            PyValueError::new_err(format!("The pickled state of {what} cannot be read back: it {}", self.reason))
        } else {
            PyValueError::new_err(format!("The pickled state of {what} cannot be read back: `{}` {}", self.path, self.reason))
        }
    }
}

/// The nodes in the state of a structure, which is a `dict` of them keyed by their names, as (name, state) pairs, in its order.
///
/// # Errors
/// When the state is not a `dict`, or one of its keys is not a `str`
pub fn structure_nodes<'py>(state: &Bound<'py, PyAny>) -> Result<Vec<(String, Bound<'py, PyAny>)>, PickleStateError> {
    let dictionary: &Bound<'py, PyDict> = state.cast::<PyDict>().map_err(|_| PickleStateError::wrong_type("a `dict`", state))?;
    let mut nodes: Vec<(String, Bound<'py, PyAny>)> = Vec::with_capacity(dictionary.len());
    for (key, node_state) in dictionary.iter() {
        let name: String = key.extract::<String>().map_err(|_| PickleStateError {
            path: String::new(),
            reason: format!("has a key which is not a `str`, `{key}`"),
        })?;
        nodes.push((name, node_state));
    }
    Ok(nodes)
}

/// `FLT_0D`, a `float`, which is unset when NaN
impl PickleState for f64 {
    fn is_unset(&self) -> bool {
        self.is_nan()
    }

    fn to_pickle_state<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        Ok(PyFloat::new(py, *self).into_any())
    }

    fn from_pickle_state(state: &Bound<'_, PyAny>) -> Result<Self, PickleStateError> {
        match state.cast::<PyFloat>() {
            Ok(float) => Ok(float.value()),
            Err(_) => Err(PickleStateError::wrong_type("a `float`", state)),
        }
    }
}

/// `INT_0D`, an `int`, which is unset when `EMPTY_INT`
impl PickleState for i32 {
    fn is_unset(&self) -> bool {
        *self == EMPTY_INT
    }

    fn to_pickle_state<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        Ok((*self).into_pyobject(py)?.into_any())
    }

    fn from_pickle_state(state: &Bound<'_, PyAny>) -> Result<Self, PickleStateError> {
        match state.cast::<PyInt>() {
            Ok(integer) => integer.extract::<i32>().map_err(|_| PickleStateError {
                path: String::new(),
                reason: format!("should be a 32-bit integer, but is {integer}"),
            }),
            Err(_) => Err(PickleStateError::wrong_type("an `int`", state)),
        }
    }
}

/// `STR_0D`, a `str`, which is unset when empty
impl PickleState for String {
    fn is_unset(&self) -> bool {
        self.is_empty()
    }

    fn to_pickle_state<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        Ok(PyString::new(py, self).into_any())
    }

    fn from_pickle_state(state: &Bound<'_, PyAny>) -> Result<Self, PickleStateError> {
        state.extract::<String>().map_err(|_| PickleStateError::wrong_type("a `str`", state))
    }
}

/// The arrays, e.g. `FLT_2D` or `INT_1D`: a NumPy array of the same element type and number of dimensions, which is unset when
/// it is empty in every dimension, as `Default::default()` makes it. An array empty in only some of its dimensions is set, so that
/// its shape is kept
impl<A: Element, D: Dimension> PickleState for Array<A, D> {
    fn is_unset(&self) -> bool {
        is_empty_in_every_dimension(self.shape())
    }

    fn to_pickle_state<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        Ok(self.to_pyarray(py).into_any())
    }

    fn from_pickle_state(state: &Bound<'_, PyAny>) -> Result<Self, PickleStateError> {
        match state.cast::<PyArray<A, D>>() {
            Ok(array) => Ok(array.to_owned_array()),
            Err(_) => {
                let dtype: Bound<'_, PyArrayDescr> = numpy::dtype::<A>(state.py());
                let expected: String = match D::NDIM {
                    Some(n_dimension) => format!("a {n_dimension}D NumPy array of `{dtype}`"),
                    None => format!("a NumPy array of `{dtype}`"),
                };
                Err(PickleStateError::wrong_type(&expected, state))
            }
        }
    }
}

/// `STR_1D`, a `list` of `str`, and an array of structures, a `list` of its elements' states, which are unset when empty. Every
/// element is in the `list`, unset or not, so that each keeps its index
impl<T: PickleState> PickleState for Vec<T> {
    fn is_unset(&self) -> bool {
        self.is_empty()
    }

    fn to_pickle_state<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let state: Bound<'py, PyList> = PyList::empty(py);
        let n_element: usize = self.len();
        for i_element in 0..n_element {
            state.append(self[i_element].to_pickle_state(py)?)?;
        }
        Ok(state.into_any())
    }

    fn from_pickle_state(state: &Bound<'_, PyAny>) -> Result<Self, PickleStateError> {
        let list: &Bound<'_, PyList> = state.cast::<PyList>().map_err(|_| PickleStateError::wrong_type("a `list`", state))?;
        let n_element: usize = list.len();
        let mut elements: Vec<T> = Vec::with_capacity(n_element);
        for i_element in 0..n_element {
            let element_state: Bound<'_, PyAny> = list.get_item(i_element).map_err(|error: PyErr| {
                PickleStateError {
                    path: String::new(),
                    reason: format!("cannot be read: {error}"),
                }
                .in_element(i_element)
            })?;
            let element: T = T::from_pickle_state(&element_state).map_err(|error: PickleStateError| error.in_element(i_element))?;
            elements.push(element);
        }
        Ok(elements)
    }
}

/// Whether an array of this shape is empty in every dimension, as `Default::default()` makes it, which is its IMAS "unset" value.
/// An array empty in only some of its dimensions is set, so that its shape is kept.
fn is_empty_in_every_dimension(shape: &[usize]) -> bool {
    let n_dimension: usize = shape.len();
    for i_dimension in 0..n_dimension {
        if shape[i_dimension] != 0 {
            return false;
        }
    }
    true
}

// ============================================================================
// Pickling a structure by walking its paths
// ============================================================================

/// The state of `structure`, an IDS or a structure generated as one is, whose paths start at `root`, e.g. `MAGNETICS_ROOT`: the
/// `dict` of its nodes which are set.
///
/// Every leaf is read through its path, as `get` reads it, and every array of structures is visited one element at a time.
///
/// # Errors
/// A leaf or an array of structures cannot be read through its path, which the generated paths do not allow
pub fn to_pickle_state_through_paths<'py, I: Any>(py: Python<'py>, structure: &I, root: &'static Node) -> PyResult<Bound<'py, PyAny>> {
    let children: &'static [Node] = root_children(root).map_err(PyValueError::new_err)?;
    let mut indices: Vec<IndexSpec> = Vec::new();
    let state: Bound<'py, PyDict> = structure_to_pickle_state(py, structure as &dyn Any, children, &mut indices)?;
    Ok(state.into_any())
}

/// Read back the state which [`to_pickle_state_through_paths`] made, onto a new structure, whose paths start at `root`.
///
/// Every array of structures is allocated to the length of its `list`, and every leaf is written through its path, as `set` writes
/// it, so that a node left out of the state stays unset.
///
/// # Errors
/// The state is not what `to_pickle_state_through_paths` makes: a node is not in the data dictionary, or holds a value of the wrong
/// kind or shape, e.g. it was pickled with a different version of the data dictionary
pub fn from_pickle_state_through_paths<I: Any + Default>(state: &Bound<'_, PyAny>, root: &'static Node) -> Result<I, PickleStateError> {
    let children: &'static [Node] = root_children(root).map_err(|reason: String| PickleStateError { path: String::new(), reason })?;
    let mut structure: I = I::default();
    let mut indices: Vec<IndexSpec> = Vec::new();
    structure_from_pickle_state(state, &mut structure as &mut dyn Any, children, &mut indices)?;
    Ok(structure)
}

/// Whether every node of `structure`, whose paths start at `root`, is unset, so that its state is the empty `dict`.
pub fn is_unset_through_paths<I: Any>(structure: &I, root: &'static Node) -> bool {
    match root_children(root) {
        Ok(children) => structure_is_unset(structure as &dyn Any, children, &[]),
        // Which nodes are set cannot be told, so the structure is taken as set, and pickling it reports the problem
        Err(_) => false,
    }
}

/// The nodes of the structure at `root`, which is always a structure in the generated paths.
fn root_children(root: &'static Node) -> Result<&'static [Node], String> {
    match &root.kind {
        NodeKind::Structure(children) => Ok(children),
        _ => Err(format!("`{}` is not a structure, so it cannot be pickled", root.name)),
    }
}

/// Whether a value read out of a leaf is the IMAS "unset" value, as `PickleState::is_unset` has it for the leaf's type: NaN,
/// `EMPTY_INT`, an empty `str` or `list`, or an array empty in every dimension.
fn value_is_unset(value: &Value) -> bool {
    match value {
        Value::Flt0d(number) => number.is_nan(),
        Value::FltNd(array) => is_empty_in_every_dimension(array.shape()),
        Value::Int0d(integer) => *integer == EMPTY_INT,
        Value::IntNd(array) => is_empty_in_every_dimension(array.shape()),
        Value::Str0d(string) => string.is_empty(),
        Value::StrList(strings) => strings.is_empty(),
        Value::StrNd(array) => is_empty_in_every_dimension(array.shape()),
    }
}

/// The state of the structure whose nodes are `nodes`, reached by `indices`: one element selected at each array of structures
/// above it.
fn structure_to_pickle_state<'py>(py: Python<'py>, structure: &dyn Any, nodes: &'static [Node], indices: &mut Vec<IndexSpec>) -> PyResult<Bound<'py, PyDict>> {
    let state: Bound<'py, PyDict> = PyDict::new(py);
    let n_node: usize = nodes.len();
    for i_node in 0..n_node {
        let node: &'static Node = &nodes[i_node];
        match &node.kind {
            NodeKind::Leaf(leaf) => {
                let value: Value =
                    (leaf.read)(structure, indices).map_err(|message: String| PyValueError::new_err(format!("`{}` cannot be read: {message}", node.name)))?;
                if !value_is_unset(&value) {
                    state.set_item(node.name, value.into_python(py)?)?;
                }
            }
            NodeKind::Structure(children) => {
                let child_state: Bound<'py, PyDict> = structure_to_pickle_state(py, structure, children, indices)?;
                // A structure all of whose nodes are unset is left out
                if !child_state.is_empty() {
                    state.set_item(node.name, child_state)?;
                }
            }
            NodeKind::ArrayOfStructures { children, length, .. } => {
                let n_element: usize =
                    length(structure, indices).map_err(|message: String| PyValueError::new_err(format!("`{}` cannot be counted: {message}", node.name)))?;
                // An empty array is left out. Otherwise every element is in the `list`, unset or not, so that each keeps its index
                if n_element > 0 {
                    let elements_state: Bound<'py, PyList> = PyList::empty(py);
                    for i_element in 0..n_element {
                        indices.push(IndexSpec::One(i_element as isize));
                        let element_state: PyResult<Bound<'py, PyDict>> = structure_to_pickle_state(py, structure, children, indices);
                        indices.pop();
                        elements_state.append(element_state?)?;
                    }
                    state.set_item(node.name, elements_state)?;
                }
            }
        }
    }
    Ok(state)
}

/// Read back `state` onto the structure whose nodes are `nodes`, reached by `indices`: one element selected at each array of
/// structures above it.
fn structure_from_pickle_state(
    state: &Bound<'_, PyAny>,
    structure: &mut dyn Any,
    nodes: &'static [Node],
    indices: &mut Vec<IndexSpec>,
) -> Result<(), PickleStateError> {
    let node_states: Vec<(String, Bound<'_, PyAny>)> = structure_nodes(state)?;
    let n_node_state: usize = node_states.len();
    let n_node: usize = nodes.len();
    for i_node_state in 0..n_node_state {
        let (name, node_state): &(String, Bound<'_, PyAny>) = &node_states[i_node_state];

        let mut node_named: Option<&'static Node> = None;
        'loop_over_nodes: for i_node in 0..n_node {
            if nodes[i_node].name == name {
                node_named = Some(&nodes[i_node]);
                break 'loop_over_nodes;
            }
        }
        let node: &'static Node = node_named.ok_or_else(|| PickleStateError::unknown_node(name))?;

        match &node.kind {
            NodeKind::Leaf(leaf) => {
                let value: Value =
                    value_from_python(node_state, leaf.data_type).map_err(|error: PyErr| unwritable(error.value(node_state.py()).to_string()).in_node(name))?;
                (leaf.write)(structure, indices, value).map_err(|error: WriteError| unwritable(write_error_message(error)).in_node(name))?;
            }
            NodeKind::Structure(children) => {
                structure_from_pickle_state(node_state, structure, children, indices).map_err(|error: PickleStateError| error.in_node(name))?;
            }
            NodeKind::ArrayOfStructures { children, edit, .. } => {
                let elements_state: &Bound<'_, PyList> = node_state
                    .cast::<PyList>()
                    .map_err(|_| PickleStateError::wrong_type("a `list`", node_state).in_node(name))?;
                let n_element: usize = elements_state.len();
                edit(structure, indices, ListEdit::Allocate { n_elements: n_element })
                    .map_err(|error: WriteError| unwritable(write_error_message(error)).in_node(name))?;
                for i_element in 0..n_element {
                    let element_state: Bound<'_, PyAny> = elements_state
                        .get_item(i_element)
                        .map_err(|error: PyErr| unwritable(error.to_string()).in_element(i_element).in_node(name))?;
                    indices.push(IndexSpec::One(i_element as isize));
                    let element_result: Result<(), PickleStateError> = structure_from_pickle_state(&element_state, structure, children, indices);
                    indices.pop();
                    element_result.map_err(|error: PickleStateError| error.in_element(i_element).in_node(name))?;
                }
            }
        }
    }
    Ok(())
}

/// Whether every node of the structure whose nodes are `nodes`, reached by `indices`, is unset.
fn structure_is_unset(structure: &dyn Any, nodes: &'static [Node], indices: &[IndexSpec]) -> bool {
    let n_node: usize = nodes.len();
    for i_node in 0..n_node {
        let node_is_unset: bool = match &nodes[i_node].kind {
            // A leaf which cannot be read is taken as set, as whether it is set cannot be told
            NodeKind::Leaf(leaf) => match (leaf.read)(structure, indices) {
                Ok(value) => value_is_unset(&value),
                Err(_) => false,
            },
            NodeKind::Structure(children) => structure_is_unset(structure, children, indices),
            NodeKind::ArrayOfStructures { length, .. } => matches!(length(structure, indices), Ok(0)),
        };
        if !node_is_unset {
            return false;
        }
    }
    true
}

/// The error for a node whose state cannot be written back, saying why.
fn unwritable(message: String) -> PickleStateError {
    PickleStateError {
        path: String::new(),
        reason: format!("cannot be written: {message}"),
    }
}

/// The message of a `WriteError`, whichever kind it is.
fn write_error_message(error: WriteError) -> String {
    match error {
        WriteError::Index(message) => message,
        WriteError::Value(message) => message,
    }
}
