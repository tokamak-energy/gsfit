//! The static description of a data dictionary.
//!
//! The generated `<ids>_paths.rs` tables are built from these types, and a
//! [`PyPath`](crate::PyPath) is a cursor over them.

use crate::{IndexSpec, ListEdit, Value, WriteError};
use std::any::Any;

/// A node in the static data dictionary description.
pub struct Node {
    pub name: &'static str,
    pub documentation: &'static str,
    pub units: &'static str,
    pub kind: NodeKind,
}

pub enum NodeKind {
    /// A nested structure; navigate into its children by name.
    Structure(&'static [Node]),
    /// An array of structures; must be indexed before navigating further.
    ArrayOfStructures {
        children: &'static [Node],
        /// Whether its elements have a `name`, so that one can be selected by it, e.g. `pf_current["BVLT"]`
        elements_are_named: bool,
        /// The function which gives its number of elements, see [`length_of_array`](crate::length_of_array). It receives the
        /// index selections gathered along the path, one per array-of-structures level above it
        length: fn(&dyn Any, &[IndexSpec]) -> Result<usize, String>,
        /// The function which grows or shrinks it, see [`edit_list`](crate::edit_list). It receives the index selections
        /// gathered along the path, one per array-of-structures level above it, and one more for the element to pop
        edit: fn(&mut dyn Any, &[IndexSpec], ListEdit) -> Result<(), WriteError>,
    },
    /// A terminal data node.
    Leaf(Leaf),
}

/// A terminal data node, paired with the functions that read it out of the IDS and write it into it.
///
/// `read` and `write` are plain `fn` pointers so the whole description stays a `static`. Each receives
/// the index selections gathered along the path, one per array-of-structures level
/// crossed, in order.
///
/// The IDS arrives as `&dyn Any` (or `&mut dyn Any`) so that one `Node` type serves every IDS; the generated
/// reader and writer downcast it back. `Path` records which IDS it was built from and `read_path` and `write_path`
/// check that before calling, so the downcast is a belt-and-braces failure rather than the primary guard.
pub struct Leaf {
    /// The data dictionary type, e.g. `"FLT_0D"`.
    pub data_type: &'static str,
    pub read: fn(&dyn Any, &[IndexSpec]) -> Result<Value, String>,
    /// Writes a value into every element the index selections select, see [`scatter`](crate::scatter)
    pub write: fn(&mut dyn Any, &[IndexSpec], Value) -> Result<(), WriteError>,
}

impl Node {
    /// The children reachable from this node, or `None` for a leaf.
    ///
    /// An array of structures only exposes its children once indexed, so that
    /// `time_slice.global_quantities` fails with a clear message rather than silently
    /// meaning `time_slice[:]`.
    pub(super) fn children(&self, indexed: bool) -> Option<&'static [Node]> {
        match &self.kind {
            NodeKind::Structure(children) => Some(children),
            NodeKind::ArrayOfStructures { children, .. } => {
                if indexed {
                    return Some(children);
                }
                None
            }
            NodeKind::Leaf(_) => None,
        }
    }
}
