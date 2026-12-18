//! The `Path` cursor Python builds by attribute access and indexing, and the functions which resolve one against an IDS:
//! reading and writing a leaf, and growing and shrinking an array of structures.

use crate::{IndexSpec, Leaf, ListEdit, Node, NodeKind, Value, WriteError, value_from_python};
use pyo3::exceptions::{PyAttributeError, PyIndexError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyByteArray, PyBytes, PySlice};
use std::any::Any;

/// One step along a data dictionary path.
#[derive(Clone, Debug)]
pub enum Segment {
    /// A named child, e.g. `global_quantities`.
    Field(&'static str),
    /// A selection within an array of structures, e.g. `[:]` or `[0]`.
    Index(IndexSpec),
}

/// A data dictionary path, built by attribute access and indexing. Holds no data.
#[pyclass(module = "gsfit_rs.imas", name = "Path", frozen)]
pub struct PyPath {
    node: &'static Node,
    segments: Vec<Segment>,
    /// Whether `node` - when it is an array of structures - has been indexed yet.
    indexed: bool,
    /// The IDS this path was built from, e.g. `"equilibrium"`. Carried down from the root
    /// so that passing a `wall` path to an `equilibrium` IDS is caught with a useful
    /// message rather than a failed downcast.
    root: &'static str,
}

impl PyPath {
    /// The root of one IDS's data dictionary.
    pub fn at_root(node: &'static Node) -> Self {
        Self {
            node,
            segments: Vec::new(),
            indexed: false,
            root: node.name,
        }
    }

    /// The index selections along this path, one per array-of-structures level, in order.
    fn index_specs(&self) -> Vec<IndexSpec> {
        let mut specs: Vec<IndexSpec> = Vec::new();
        for segment in &self.segments {
            if let Segment::Index(spec) = segment {
                specs.push(spec.clone());
            }
        }
        specs
    }

    /// The path as an IMAS-style string, e.g. `time_slice(:)/global_quantities/ip`.
    fn as_imas_string(&self) -> String {
        let mut rendered: String = String::new();
        for segment in &self.segments {
            match segment {
                Segment::Field(name) => {
                    if !rendered.is_empty() {
                        rendered.push('/');
                    }
                    rendered.push_str(name);
                }
                Segment::Index(spec) => {
                    let inside: String = match spec {
                        IndexSpec::One(index) => index.to_string(),
                        IndexSpec::Slice { start, stop, step } => {
                            let start_text: String = start.map(|value| value.to_string()).unwrap_or_default();
                            let stop_text: String = stop.map(|value| value.to_string()).unwrap_or_default();
                            match step {
                                None => format!("{start_text}:{stop_text}"),
                                Some(step) => format!("{start_text}:{stop_text}:{step}"),
                            }
                        }
                        IndexSpec::Many(indices) => {
                            let rendered_indices: Vec<String> = indices.iter().map(|index| index.to_string()).collect();
                            rendered_indices.join(",")
                        }
                        // Quoted, so that a name is never mistaken for a position
                        IndexSpec::Name(name) => format!("{name:?}"),
                    };
                    rendered.push_str(&format!("({inside})"));
                }
            }
        }
        rendered
    }
}

#[pymethods]
impl PyPath {
    fn __getattr__(&self, name: &str) -> PyResult<PyPath> {
        // Python probes objects with dunder and private names (`__deepcopy__`,
        // `_ipython_canary_...`); no data dictionary name starts with an underscore, so
        // reject these before producing a "did you mean" message about them.
        if name.starts_with('_') {
            return Err(PyAttributeError::new_err(name.to_string()));
        }

        let children: &'static [Node] = match self.node.children(self.indexed) {
            Some(children) => children,
            None => match &self.node.kind {
                NodeKind::ArrayOfStructures { .. } => {
                    let array_name: &str = self.node.name;
                    return Err(PyAttributeError::new_err(format!(
                        "`{array_name}` is an array of structures; index it before reading `{name}`, \
                         e.g. `.{array_name}[:].{name}` or `.{array_name}[0].{name}`"
                    )));
                }
                _ => {
                    return Err(PyAttributeError::new_err(format!(
                        "`{}` is a data node ({}); it has no child `{}`",
                        self.as_imas_string(),
                        self.node.name,
                        name
                    )));
                }
            },
        };

        for child in children {
            if child.name == name {
                let mut segments: Vec<Segment> = self.segments.clone();
                segments.push(Segment::Field(child.name));
                return Ok(PyPath {
                    node: child,
                    segments,
                    indexed: false,
                    root: self.root,
                });
            }
        }

        let available: Vec<&str> = children.iter().map(|child| child.name).collect();
        Err(PyAttributeError::new_err(format!(
            "`{}` has no child `{}`. Available: {}",
            self.node.name,
            name,
            available.join(", ")
        )))
    }

    fn __getitem__(&self, index: &Bound<'_, PyAny>) -> PyResult<PyPath> {
        let elements_are_named: bool = match &self.node.kind {
            NodeKind::ArrayOfStructures { elements_are_named, .. } => *elements_are_named,
            _ => {
                return Err(PyTypeError::new_err(format!(
                    "`{}` is not an array of structures and cannot be indexed",
                    self.node.name
                )));
            }
        };

        if self.indexed {
            return Err(PyIndexError::new_err(format!("`{}` has already been indexed", self.node.name)));
        }

        // Bytes are a sequence of ints, so would otherwise be taken for a list of positions: `b"DIV"` for `[68, 73, 86]`
        if index.is_instance_of::<PyBytes>() || index.is_instance_of::<PyByteArray>() {
            return Err(PyTypeError::new_err(format!(
                "`{}` cannot be indexed with bytes; a name is a str",
                self.node.name
            )));
        }

        let spec: IndexSpec = if let Ok(name) = index.extract::<String>() {
            if !elements_are_named {
                return Err(PyTypeError::new_err(format!(
                    "`{}` cannot be indexed by name, as its elements have no `name`",
                    self.node.name
                )));
            }
            IndexSpec::Name(name)
        } else if let Ok(slice) = index.cast::<PySlice>() {
            IndexSpec::Slice {
                start: slice.getattr("start")?.extract()?,
                stop: slice.getattr("stop")?.extract()?,
                step: slice.getattr("step")?.extract()?,
            }
        } else if let Ok(single) = index.extract::<isize>() {
            IndexSpec::One(single)
        } else if let Ok(many) = index.extract::<Vec<isize>>() {
            IndexSpec::Many(many)
        } else {
            return Err(PyTypeError::new_err(
                "an array of structures must be indexed with an int, a slice, a list of ints, or, where its elements have a `name`, a str",
            ));
        };

        let mut segments: Vec<Segment> = self.segments.clone();
        segments.push(Segment::Index(spec));

        Ok(PyPath {
            node: self.node,
            segments,
            indexed: true,
            root: self.root,
        })
    }

    /// The names reachable from here; drives tab completion in the REPL.
    fn __dir__(&self) -> Vec<String> {
        let mut names: Vec<String> = Vec::new();
        if let Some(children) = self.node.children(self.indexed) {
            for child in children {
                names.push(child.name.to_string());
            }
        }
        names
    }

    fn __repr__(&self) -> String {
        let rendered: String = self.as_imas_string();
        if rendered.is_empty() {
            return format!("Path({})", self.root);
        }
        format!("Path({rendered})")
    }

    /// The units of this node, e.g. `"A"`. Empty when the data dictionary gives none.
    ///
    /// Named without a leading underscore because no equilibrium field is called `units`.
    /// `path` would collide (`grids_ggd/.../path`), which is why the path string is on
    /// `__repr__` instead.
    #[getter]
    fn units(&self) -> &'static str {
        self.node.units
    }

    /// The data dictionary description of this node.
    #[getter]
    fn documentation(&self) -> &'static str {
        self.node.documentation
    }

    /// The data dictionary type of this node, e.g. `"FLT_0D"`, or `""` for a structure.
    #[getter]
    fn data_type(&self) -> &'static str {
        match &self.node.kind {
            NodeKind::Leaf(leaf) => leaf.data_type,
            _ => "",
        }
    }
}

/// Read `path` out of `ids`, which is named `ids_name` (e.g. `"equilibrium"`).
///
/// Shared by every IDS wrapper in `ids.rs`, and by the classes of `gsfit_python_bindings` which own an IDS, so
/// that those can be read in place: a path holds no data, so reading one needs only a borrow of
/// the IDS, never a copy of it.
///
/// It lives here rather than with the wrappers because it needs the private parts of the
/// path: which IDS it was built from, and the index selections along it.
pub fn read_path<'py, I: Any>(py: Python<'py>, ids: &I, ids_name: &str, path: &PyPath) -> PyResult<Bound<'py, PyAny>> {
    check_root(path, ids_name)?;

    let leaf: &Leaf = match &path.node.kind {
        NodeKind::Leaf(leaf) => leaf,
        _ => {
            let available: Vec<String> = path.__dir__();
            return Err(PyTypeError::new_err(format!(
                "`{}` is not a data node, so it cannot be read. Available children: {}",
                path.__repr__(),
                available.join(", ")
            )));
        }
    };

    let indices: Vec<IndexSpec> = path.index_specs();
    let value: Value = (leaf.read)(ids as &dyn Any, &indices).map_err(|message| PyIndexError::new_err(format!("{}: {}", path.as_imas_string(), message)))?;

    value.into_python(py)
}

/// Write `value` at `path` into `ids`, which is named `ids_name` (e.g. `"equilibrium"`): the reverse of [`read_path`].
///
/// The value has the shape a read of the same path gives, except that the data's own dimensions can have any length; see
/// [`scatter`](crate::scatter). It lives here, beside `read_path`, for the same reason: it needs the private parts of the
/// path.
///
/// # Errors
/// `TypeError` when the path starts at another IDS, does not end at data, or the value is not of the data's kind;
/// `IndexError` when the index selections do not select elements of the IDS; `ValueError` when the value does not have the
/// shape needed
pub fn write_path<I: Any>(ids: &mut I, ids_name: &str, path: &PyPath, value: &Bound<'_, PyAny>) -> PyResult<()> {
    check_root(path, ids_name)?;

    let leaf: &Leaf = match &path.node.kind {
        NodeKind::Leaf(leaf) => leaf,
        _ => {
            let available: Vec<String> = path.__dir__();
            return Err(PyTypeError::new_err(format!(
                "`{}` is not a data node, so it cannot be written. Available children: {}",
                path.__repr__(),
                available.join(", ")
            )));
        }
    };

    // Raised again as the same Python exception, naming the path
    let value: Value = value_from_python(value, leaf.data_type).map_err(|error: PyErr| {
        let py: Python<'_> = value.py();
        PyErr::from_type(error.get_type(py), format!("{}: {}", path.as_imas_string(), error.value(py)))
    })?;

    let indices: Vec<IndexSpec> = path.index_specs();
    (leaf.write)(ids as &mut dyn Any, &indices, value).map_err(|error: WriteError| match error {
        WriteError::Index(message) => PyIndexError::new_err(format!("{}: {}", path.as_imas_string(), message)),
        WriteError::Value(message) => PyValueError::new_err(format!("{}: {}", path.as_imas_string(), message)),
    })
}

/// Allocate, pop from or clear the array of structures at `path` in `ids`, which is named `ids_name`; see
/// [`edit_list`](crate::edit_list).
///
/// To allocate or clear, `path` names the array itself, not indexed; to pop, one element of it, indexed by an integer or a
/// name. Every array of structures above it is indexed by an integer or a name, so that exactly one array is named.
///
/// # Errors
/// `TypeError` when the path starts at another IDS, or does not end at an array of structures; `IndexError` when it does not
/// name exactly one array, or one element of it to pop, or an index is out of range, or a name is not found; `ValueError`
/// when allocating fewer elements than the array holds already
pub fn edit_path<I: Any>(ids: &mut I, ids_name: &str, path: &PyPath, list_edit: ListEdit) -> PyResult<()> {
    check_root(path, ids_name)?;

    let edit: fn(&mut dyn Any, &[IndexSpec], ListEdit) -> Result<(), WriteError> = match &path.node.kind {
        NodeKind::ArrayOfStructures { edit, .. } => *edit,
        _ => {
            return Err(PyTypeError::new_err(format!("`{}` is not an array of structures", path.__repr__())));
        }
    };

    // What the path must end at, for the errors: the array itself to allocate or clear, one element of it to pop
    let selected: &str = match list_edit {
        ListEdit::Allocate { .. } | ListEdit::Clear => {
            if path.indexed {
                return Err(PyIndexError::new_err(format!(
                    "`{}` selects elements of an array of structures; give the array itself, not indexed",
                    path.__repr__()
                )));
            }
            "array of structures"
        }
        ListEdit::Pop => {
            if !path.indexed {
                return Err(PyIndexError::new_err(format!(
                    "`{}` is an array of structures; give the element to pop, by its index or its name",
                    path.__repr__()
                )));
            }
            "element"
        }
    };

    let indices: Vec<IndexSpec> = path.index_specs();
    let n_indices: usize = indices.len();
    for i_index in 0..n_indices {
        if !indices[i_index].is_scalar() {
            return Err(PyIndexError::new_err(format!(
                "`{}` selects more than one {selected}; index every array of structures on the path with one integer or one name",
                path.__repr__()
            )));
        }
    }

    edit(ids as &mut dyn Any, &indices, list_edit).map_err(|error: WriteError| match error {
        WriteError::Index(message) => PyIndexError::new_err(format!("{}: {}", path.as_imas_string(), message)),
        WriteError::Value(message) => PyValueError::new_err(format!("{}: {}", path.as_imas_string(), message)),
    })
}

/// Check that `path` was built for the IDS named `ids_name`, e.g. from `equilibrium_paths` for an Equilibrium IDS.
///
/// # Errors
/// `TypeError` naming the paths to use
fn check_root(path: &PyPath, ids_name: &str) -> PyResult<()> {
    if path.root != ids_name {
        return Err(PyTypeError::new_err(format!(
            "this is a `{ids_name}` IDS, but `{}` starts at `{}`; use `{ids_name}_paths`",
            path.__repr__(),
            path.root
        )));
    }
    Ok(())
}
