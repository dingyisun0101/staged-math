//! Native, precision-preserving building blocks for spatial and categorical models.
//! No execution runtime or hidden random state is required.
mod coordinate;
mod graph;
mod labels;
mod spatial;
mod weighted;
pub use coordinate::SpatialReal;
pub use graph::{GraphError, NeighborGraph, Reduction};
pub use labels::{LabelChange, LabelError, label_counts, replace_label, validate_label_counts};
pub use spatial::{SpatialIndex, SpatialIndexError};
pub use weighted::{WeightError, WeightedIndex};
