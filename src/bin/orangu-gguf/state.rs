// Copyright (C) 2026 The orangu community
//
// This program is free software: you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation, either version 3 of the License, or
// (at your option) any later version.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
// GNU General Public License for more details.
//
// You should have received a copy of the GNU General Public License
// along with this program. If not, see <https://www.gnu.org/licenses/>.

//! Where a run's state is kept: every weight, its gradient and the
//! optimizer's two moments, four floats a parameter.
//!
//! In memory, unless the manifest's `state` is `disk`: then in files of the
//! work directory that are mapped in their place, so a model larger than the
//! machine's memory trains too, at the pace of its disk. That is asked for
//! and never chosen here, since it loads a disk without pause for as long as
//! the run lasts. What does not fit where it is to go is refused before
//! anything is fetched.

use crate::aligned;
use anyhow::{Result, bail};
use serde::Deserialize;
use std::path::Path;

/// Bytes of state a parameter takes: the weight, the gradient and the two
/// moments, or the gradient left out when a checkpoint is only written out.
fn state_bytes(parameters: usize, training: bool) -> u64 {
    parameters as u64 * if training { 16 } else { 12 }
}

/// Bytes a parameter takes in a checkpoint: the weight and the moments.
const CHECKPOINT_BYTES: u64 = 12;

/// What a run asks of the machine.
#[derive(Debug, Clone, Copy)]
pub struct Need {
    /// Parameters trained, a multi-token-prediction head's among them.
    pub parameters: usize,
    /// The blocks they are in.
    pub blocks: usize,
    /// Whether the run trains, rather than writing a checkpoint out.
    pub training: bool,
    /// Checkpoints on the disk at once that are not there yet: the one being
    /// written, and the one before it.
    pub checkpoints: u64,
}

/// Where the state goes: the manifest's `state`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Place {
    #[default]
    Memory,
    Disk,
}

impl Need {
    fn state(&self) -> u64 {
        state_bytes(self.parameters, self.training)
    }

    /// The state, and a gradient buffer holding the blocks a pass has not
    /// handed over yet.
    fn memory(&self) -> u64 {
        let block = self.parameters as u64 * 4 / self.blocks.max(1) as u64;
        self.state() + if self.training { 2 * block } else { 0 }
    }

    fn checkpoints(&self) -> u64 {
        self.parameters as u64 * CHECKPOINT_BYTES * self.checkpoints
    }

    /// Whether `place` holds this run's state on a machine with `memory` and
    /// `disk` bytes free, either unknown where it cannot be read.
    fn check(&self, place: Place, memory: Option<u64>, disk: Option<u64>) -> Result<()> {
        let taken = format!(
            "{} parameters take {} of state to train",
            self.parameters,
            size(self.state())
        );
        let on_disk = self.state() + self.checkpoints();
        match place {
            Place::Memory => match memory {
                Some(free) if self.memory() > free => bail!(
                    "{taken}, and {} of memory is free. Choose a smaller \"training_size\", or \
                     set \"state\": \"disk\" to keep it in files in \"work_dir\", which needs {} \
                     there, on an internal disk that takes constant writing",
                    size(free),
                    size(on_disk)
                ),
                _ => Ok(()),
            },
            Place::Disk if !cfg!(unix) => {
                bail!("\"state\": \"disk\" is not available on this system")
            }
            Place::Disk => match disk {
                Some(free) if on_disk > free => bail!(
                    "{taken}, and with its checkpoints {} of disk, where {} is free in the work \
                     directory. Set \"work_dir\" to a larger disk, or choose a smaller \
                     \"training_size\"",
                    size(on_disk),
                    size(free)
                ),
                _ => Ok(()),
            },
        }
    }
}

fn size(bytes: u64) -> String {
    format!("{:.1} GB", bytes as f64 / 1e9)
}

/// Checks that the state of the run fits `place`, and says where it is.
/// Everything [`crate::aligned::Aligned::state`] makes afterwards goes there.
pub fn settle(need: &Need, place: Place, work: &Path) -> Result<()> {
    need.check(
        place,
        crate::train::available_memory(),
        orangu::os::available_space(work),
    )?;
    match place {
        Place::Memory => println!("state       {} in memory", size(need.state())),
        Place::Disk => {
            aligned::keep_state_in(work);
            println!(
                "state       {} in files under {}",
                size(need.state()),
                work.display()
            );
        }
    }
    Ok(())
}

/// Refuses a model a node of the channel cannot hold: its weights and its
/// gradient, which a node keeps in memory.
pub fn node_holds(parameters: usize) -> Result<()> {
    let wanted = parameters as u64 * 8;
    if let Some(free) = crate::train::available_memory()
        && wanted > free
    {
        bail!(
            "{parameters} parameters take {} of memory on a node, and {} is free",
            size(wanted),
            size(free)
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const NEED: Need = Need {
        parameters: 1_000_000_000,
        blocks: 20,
        training: true,
        checkpoints: 2,
    };
    const GB: u64 = 1_000_000_000;

    /// 16 GB of state and the gradient of two blocks of twenty.
    #[test]
    fn a_state_past_the_memory_is_refused_and_not_moved_to_disk() {
        let check = |memory| NEED.check(Place::Memory, memory, Some(1000 * GB));
        check(Some(17 * GB)).unwrap();
        check(None).unwrap();
        let refused = check(Some(16 * GB)).unwrap_err().to_string();
        assert!(
            refused.contains("16.0 GB of memory is free")
                && refused.contains("\"state\": \"disk\"")
                && refused.contains("needs 40.0 GB"),
            "{refused}"
        );
    }

    /// 16 GB of state and two checkpoints of 12.
    #[cfg(unix)]
    #[test]
    fn a_state_past_the_disk_is_refused() {
        let check = |disk| NEED.check(Place::Disk, Some(GB), Some(disk));
        check(40 * GB).unwrap();
        let refused = check(39 * GB).unwrap_err().to_string();
        assert!(
            refused.contains("40.0 GB of disk, where 39.0 GB is free"),
            "{refused}"
        );
    }
}
