//! Canonical ordered UTF-8 records. Restoration recomputes every derived seed.
use super::{ExperimentRng, Purpose, RandomError, Stream, domain};
use std::fmt::Write;

const VERSION: &str = "staged-math/experiment-rng/v1";
const METHOD: &str = "splitmix64_indexed\t1\tu64_decimal";

impl ExperimentRng {
    /// Persist the mapping version, generator, seed encoding, root, purpose
    /// registry, pairing decisions and resolved seeds in stable key order.
    pub fn record(&self) -> String {
        let count: usize = self.cases.values().map(|case| case.seeds.len()).sum();
        let mut text = format!(
            "{VERSION}\n{METHOD}\n{}\n{}\t{count}\n",
            self.root,
            self.purposes.len()
        );
        for (name, id) in &self.purposes {
            let kind = if domain(name) == *id {
                "named"
            } else {
                "purpose"
            };
            writeln!(text, "{kind}\t{name}\t{id}").unwrap();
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
        if lines.next() != Some(VERSION) || lines.next() != Some(METHOD) {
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
                ["named", name, _] => purposes.push(Purpose::named(name)),
                ["purpose", name, id] => purposes.push(Purpose::fixed(name, number(id)?)),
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
