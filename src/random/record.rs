//! Canonical ordered UTF-8 records. Restoration recomputes every derived seed.
use super::{
    ExperimentRng, NormalTransform, Purpose, RandomError, Stream, domain, sampling::Recipe,
};
use std::fmt::Write;

const VERSION: &str = "staged-math/experiment-rng/v1";
const SAMPLED: &str = "staged-math/experiment-rng/v2";
const METHOD: &str = "splitmix64_indexed\t1\tu64_decimal";

impl Recipe {
    fn encode(self) -> (&'static str, String) {
        let transform = |t| match t {
            NormalTransform::Host => String::from("host"),
            NormalTransform::Cuda => String::from("cuda"),
        };
        match self {
            Self::Word(draw) => ("word-v1", draw.to_string()),
            Self::Unit32(draw) => ("unit-f32-v1", draw.to_string()),
            Self::Unit64(draw) => ("unit-f64-v1", draw.to_string()),
            Self::Index(upper) => ("index-v1", upper.to_string()),
            Self::Normal32(t) => ("normal-f32-v1", transform(t)),
            Self::Normal64(t) => ("normal-f64-v1", transform(t)),
        }
    }

    fn decode(tag: &str, parameter: &str) -> Result<Self, RandomError> {
        let number = || {
            parameter
                .parse::<u64>()
                .map_err(|_| RandomError::InvalidRecord)
        };
        let transform = || match parameter {
            "host" => Ok(NormalTransform::Host),
            "cuda" => Ok(NormalTransform::Cuda),
            _ => Err(RandomError::InvalidRecord),
        };
        Ok(match tag {
            "word-v1" => Self::Word(number()?),
            "unit-f32-v1" => Self::Unit32(number()?),
            "unit-f64-v1" => Self::Unit64(number()?),
            "index-v1" => Self::Index(number()?),
            "normal-f32-v1" => Self::Normal32(transform()?),
            "normal-f64-v1" => Self::Normal64(transform()?),
            _ => return Err(RandomError::UnsupportedVersion),
        })
    }
}

impl ExperimentRng {
    /// Persist the mapping version, generator, seed encoding, root, purpose
    /// registry, pairing decisions and resolved seeds in stable key order.
    pub fn record(&self) -> String {
        let count: usize = self.cases.values().map(|case| case.seeds.len()).sum();
        let version = if self.purposes.values().any(|(_, r)| r.is_some()) {
            SAMPLED
        } else {
            VERSION
        };
        let mut text = format!(
            "{version}\n{METHOD}\n{}\n{}\t{count}\n",
            self.root,
            self.purposes.len()
        );
        for (name, (id, recipe)) in &self.purposes {
            let kind = if domain(name) == *id {
                "named"
            } else {
                "purpose"
            };
            write!(text, "{kind}\t{name}\t{id}").unwrap();
            if let Some(recipe) = recipe {
                let (tag, parameter) = recipe.encode();
                write!(text, "\t{tag}\t{parameter}").unwrap();
            }
            text.push('\n');
        }
        for (case, data) in &self.cases {
            let group = data.group.as_deref().unwrap_or("");
            for (replicate, seed) in &data.seeds {
                writeln!(text, "stream\t{case}\t{replicate}\t{group}\t{seed}").unwrap();
            }
        }
        text.push_str("end\n");
        text
    }

    /// Restore the exact stream set. Reject unknown methods and formats,
    /// stale seeds, invalid assignments, noncanonical order or truncation.
    /// The application associates this record with the expected experiment.
    pub fn restore(record: &str) -> Result<Self, RandomError> {
        let invalid = RandomError::InvalidRecord;
        let mut lines = record
            .strip_suffix("end\n")
            .ok_or(invalid)?
            .split_terminator('\n');
        if !matches!(lines.next(), Some(VERSION | SAMPLED)) || lines.next() != Some(METHOD) {
            return Err(RandomError::UnsupportedVersion);
        }
        let number = |s: &str| s.parse::<u64>().map_err(|_| invalid);
        let root = number(lines.next().ok_or(invalid)?)?;
        // Compare counts with actual data below. Do not allocate based on file claims.
        let _counts = lines.next().ok_or(invalid)?;
        let mut purposes = Vec::new();
        let mut streams = Vec::new();
        for line in lines {
            let fields: Vec<_> = line.split('\t').collect();
            match fields.as_slice() {
                [kind @ ("named" | "purpose"), name, id, extra @ ..] => {
                    let mut purpose = if *kind == "named" {
                        Purpose::named(name)
                    } else {
                        Purpose::fixed(name, number(id)?)
                    };
                    purpose.recipe = match extra {
                        [] => None,
                        [tag, parameter] => Some(Recipe::decode(tag, parameter)?),
                        _ => return Err(invalid),
                    };
                    purposes.push(purpose);
                }
                ["stream", case, replicate, "", _] => {
                    streams.push(Stream::independent(case, number(replicate)?))
                }
                ["stream", case, replicate, group, _] => {
                    streams.push(Stream::paired(case, number(replicate)?, group))
                }
                _ => return Err(invalid),
            }
        }
        let result = Self::splitmix64_v1(root, streams, purposes)?;
        // Includes the saved seeds. Never accept them on trust or silently
        // replace them with new seeds from a different stream mapping.
        if result.record() != record {
            return Err(invalid);
        }
        Ok(result)
    }
}
