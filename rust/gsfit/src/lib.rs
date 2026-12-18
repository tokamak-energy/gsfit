//! GSFit: free-boundary equilibrium reconstruction, solving the Grad-Shafranov equation.
//!
//! This crate is the calculation, with no Python in it, so that bindings to any language can be built on it:
//! `gsfit_python_bindings` exposes it to Python as `gsfit_rs`.

// Load public modules
pub mod analytic_grad_shafranov;
pub mod circuit_equations;
pub mod grad_shafranov;
pub mod greens;
pub mod greens_storage;
pub mod plasma_current_sources;
pub mod settings;
pub mod source_functions;

// Load private modules
mod core_profiles;
mod equilibrium_post_processor;
mod magnetic_sensors;
mod magnetics;
mod material_properties;
mod pf_active;
mod pf_passive;

// Load public structs and functions for Doctests
// Doctests are compiled as their own tiny standalone crate linked against `gsfit` exactly like an external user would.
// We must therefore expose all structures and functions which have an example.
// But we mark them as "hidden", as they are not the intended public API (note, they are still technically public).
#[doc(hidden)]
pub mod plasma_geometry;

// Future modules
// mod solovev_equilibrium;
// pub use solovev_equilibrium::run_solovev;
