//! Additive Schwarz preconditioner `M⁻¹ = Σ ωᵢ Rᵢᵀ Aᵢ⁻¹ Rᵢ` as an
//! [`Operator`](crate::Operator).

mod preconditioner;

pub use preconditioner::SchwarzPreconditioner;
