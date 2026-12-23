//! Bind cross-provider qualification to the exact active sampling contract.
use super::{ExperimentRng, NormalTransform, Purpose};
use crate::compute::{
    CheckpointSchema, Cpu, Error, Gpu, MigrationSampling, MigrationSchema, Result,
};
use std::{collections::BTreeMap, fmt::Write};

impl ExperimentRng {
    /// Prepare bitwise migration for an indexed case and replicate. Declare
    /// every purpose sampled inline after restart. Omit reserved domains and
    /// already materialized inputs. The model revision and numerical identity
    /// must cover the meaning of event coordinates and captured parameters.
    ///
    /// Native normals keep the registered transform even for independent
    /// cases. Separate normal generation from the consuming operation to move
    /// a consumer while preserving the transform. Use the deterministic
    /// compute contract when continuation has no random draws.
    pub fn migration_schema<'a, 'b>(
        &self,
        schema: &'a CheckpointSchema,
        numerical: &str,
        case: &str,
        replicate: u64,
        active: impl IntoIterator<Item = Purpose<'b>>,
    ) -> Result<MigrationSchema<'a>> {
        let seed = self
            .resolved_seed(case, replicate)
            .map_err(|_| Error::CheckpointSchema("unknown indexed stream"))?;
        let mut purposes = BTreeMap::new();
        for purpose in active {
            let recipe = purpose
                .recipe
                .ok_or(Error::CheckpointSchema("missing sampler identity"))?;
            if self.purposes.get(purpose.name) != Some(&(purpose.id, Some(recipe)))
                || purposes.insert(purpose.name, recipe).is_some()
            {
                return Err(Error::CheckpointSchema(
                    "undeclared, changed or repeated sampler",
                ));
            }
        }
        if purposes.is_empty() {
            return Err(Error::CheckpointSchema("missing active sampler"));
        }
        // Exact validated names contain no record delimiters. Preserve the
        // complete assignment as well as the selected stream and purpose set.
        let mut record = self.record();
        writeln!(record, "continuation-v1\t{case}\t{replicate}\t{seed}").unwrap();
        for name in purposes.keys() {
            writeln!(record, "active\t{name}").unwrap();
        }
        let migration = schema.bitwise_migration(numerical, MigrationSampling::Indexed(&record))?;
        let device = migration.provider().0;
        for recipe in purposes.values() {
            let compatible = match recipe.transform() {
                None => true,
                Some(NormalTransform::Host) => device == Cpu,
                Some(NormalTransform::Cuda) => device == Gpu && cfg!(feature = "cuda"),
            };
            if !compatible {
                return Err(Error::IncompatibleCheckpoint);
            }
        }
        Ok(migration)
    }
}
