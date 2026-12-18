// The settings the equilibrium is reconstructed with, read from their XML into structs.
// The XML schema is the source of truth: the structs are generated from it by `python/gsfit/settings_schema/_generate_rust_schema.py`.
// They are kept with the Rust class they configure, `GradShafranov`, not in its IDS, as an IDS can also be made by another code.
// The other IDSs' settings are not read by Rust: a database reader writes their XML to `<ids>/code/parameters`.

// Load submodules
#[allow(dead_code, reason = "generated from the XML schema, so holds settings the Rust code may not read")]
pub mod settings_equilibrium;
pub(crate) mod settings_leaf_readers;
