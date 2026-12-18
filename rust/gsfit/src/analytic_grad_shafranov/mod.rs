// Analytic solutions to the Grad–Shafranov equation.
//
// These generate self-consistent, free-boundary equilibria (flux + external PF-coil
// currents) that GSFit can be asked to reconstruct.

// Load submodules
mod analytic_equilibrium_error;

// Public submodules: each analytic equilibrium keeps its own types, e.g. its `Solution`, in its own namespace, as its Python module does
pub mod buxton_prokopyszyn;
pub mod guazzotto_freidberg;

// Public flattened exports
pub use analytic_equilibrium_error::AnalyticEquilibriumError;
