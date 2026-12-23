//! Freeze an experiment's ordered real widths independently of runtime plans.
//! The application owns durable storage and the rest of the experiment manifest.
use crate::{Error, F32, F64, Real, Representation, Result, compute::Plan};

const FORMAT: &str = "staged-math/real-precision/v1";
type Width = Representation<Real>;

/// One experiment's selection of real widths. The first successful preparation
/// fixes the assignment. Use [Self::record] before execution and [Self::restore]
/// on subsequent launches. Group order is part of the model's contract.
///
/// This record carries no input values, hardware choices or checkpoint data.
/// Keep one owner for initial selection when launching workers concurrently.
pub struct ExperimentPrecision<const N: usize> {
    experiment: String,
    model: String,
    groups: [String; N],
    widths: Option<[Width; N]>,
}

impl<const N: usize> ExperimentPrecision<N> {
    /// Begin a new experiment. Supply a stable experiment identifier, a versioned
    /// model identifier and one unique name per representation group, in order.
    pub fn new(experiment: &str, model: &str, groups: [&str; N]) -> Result<Self> {
        if !(1..=12).contains(&N)
            || !valid_label(experiment)
            || !valid_label(model)
            || groups.iter().enumerate().any(|(i, group)| {
                !valid_label(group) || group.contains('=') || groups[..i].contains(group)
            })
        {
            return Err(Error::Kernel("invalid experiment precision identifiers"));
        }
        Ok(Self {
            experiment: experiment.to_owned(),
            model: model.to_owned(),
            groups: groups.map(str::to_owned),
            widths: None,
        })
    }

    /// Read the complete versioned record against the expected experiment,
    /// model and ordered group names. No missing or invalid record starts a
    /// new selection. Current permissions are rechecked during preparation.
    pub fn restore(experiment: &str, model: &str, groups: [&str; N], record: &str) -> Result<Self> {
        let mut result = Self::new(experiment, model, groups)?;
        let invalid = || Error::Kernel("invalid experiment precision record");
        let mut lines = record.strip_suffix('\n').ok_or_else(invalid)?.split('\n');
        if lines.next() != Some(FORMAT) {
            return Err(Error::Kernel("unsupported experiment precision format"));
        }
        if lines.next() != Some(experiment) || lines.next() != Some(model) {
            return Err(Error::Kernel("experiment or model revision mismatch"));
        }
        let mut widths = [F64.key(); N];
        for (group, width) in groups.iter().zip(&mut widths) {
            let (label, token) = lines
                .next()
                .and_then(|line| line.split_once('='))
                .ok_or_else(invalid)?;
            if label != *group {
                return Err(Error::Kernel("precision group identity or order mismatch"));
            }
            *width = match token {
                "f32" => F32.key(),
                "f64" => F64.key(),
                _ => return Err(Error::Kernel("unsupported recorded real representation")),
            };
        }
        if lines.next().is_some() {
            return Err(invalid());
        }
        result.widths = Some(widths);
        Ok(result)
    }

    /// Return the selected group widths, or `None` before initial preparation.
    pub fn widths(&self) -> Option<[Width; N]> {
        self.widths
    }

    /// Produce canonical UTF-8 text for the application to persist. Width
    /// names are stable format tokens, independent of process-local type IDs.
    pub fn record(&self) -> Result<String> {
        let widths = self
            .widths
            .ok_or(Error::Kernel("experiment precision is unresolved"))?;
        let mut record = format!("{FORMAT}\n{}\n{}\n", self.experiment, self.model);
        for (group, width) in self.groups.iter().zip(widths) {
            record.push_str(group);
            record.push('=');
            record.push_str(token(width)?);
            record.push('\n');
        }
        Ok(record)
    }

    /// Only a fully prepared, encodable assignment may establish the record.
    pub(super) fn freeze(&mut self, widths: [Width; N]) -> Result<()> {
        if let Some(previous) = self.widths {
            if previous != widths {
                return Err(Error::Kernel("experiment precision changed during replay"));
            }
        } else {
            for width in widths {
                token(width)?;
            }
            self.widths = Some(widths);
        }
        Ok(())
    }

    /// A frozen assignment has no remaining precision decision to cost.
    pub(super) fn estimates<K, C: Into<Option<u128>>, F: Fn(usize, K, &Plan) -> C>(
        &self,
        estimate: F,
    ) -> impl Fn(usize, K, &Plan) -> Option<u128> {
        let initial = self.widths.is_none();
        move |index, key, plan| initial.then(|| estimate(index, key, plan).into()).flatten()
    }
}

fn valid_label(label: &str) -> bool {
    !label.is_empty() && label.trim() == label && !label.chars().any(char::is_control)
}

fn token(width: Width) -> Result<&'static str> {
    if width == F32.key() {
        Ok("f32")
    } else if width == F64.key() {
        Ok("f64")
    } else {
        Err(Error::Kernel(
            "real representation has no stable precision token",
        ))
    }
}
