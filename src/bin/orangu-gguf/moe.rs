// Copyright (C) 2027 The orangu community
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

//! The mixture of experts a manifest asks for.
//!
//! Every block's feed-forward is a mixture: a router sends each token to a
//! few of the block's experts, beside a shared expert every token passes
//! through. A training size has a mixture of its own; the manifest's `moe`
//! changes the parts it names, and `--moe` changes them again for one run.

use crate::model4::Size;
use anyhow::{Context, Result, bail};
use serde::Deserialize;

/// What a row of a weight matrix has to divide by for every weight format
/// to take it.
const ROW_BLOCK: usize = 256;

/// The most experts a block may have.
pub(super) const MOST_EXPERTS: usize = 512;

/// The parts of a mixture that differ from the training size's own.
#[derive(Debug, Clone, Default, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Moe {
    /// Routed experts in each block.
    #[serde(default)]
    pub experts: Option<usize>,
    /// How many of them each token is sent to.
    #[serde(default)]
    pub used: Option<usize>,
    /// A routed expert's hidden width.
    #[serde(default)]
    pub width: Option<usize>,
    /// The shared expert's hidden width.
    #[serde(default)]
    pub shared_width: Option<usize>,
    /// The weight of the load-balancing term in the objective.
    #[serde(default)]
    pub balance: Option<f32>,
}

impl Moe {
    /// `experts=16,used=4`: the manifest's keys, any of them.
    pub fn parse(text: &str) -> Result<Self> {
        fn set<T: std::str::FromStr>(field: &mut Option<T>, key: &str, value: &str) -> Result<()>
        where
            T::Err: std::error::Error + Send + Sync + 'static,
        {
            let value = value
                .parse()
                .with_context(|| format!("{key}={value} is not a number it can be"))?;
            if field.replace(value).is_some() {
                bail!("{key} is given twice");
            }
            Ok(())
        }
        let mut moe = Moe::default();
        for part in text.split(',') {
            let (key, value) = part
                .split_once('=')
                .with_context(|| format!("{part:?} is not KEY=VALUE, as in experts=16,used=4"))?;
            let (key, value) = (key.trim(), value.trim());
            match key {
                "experts" => set(&mut moe.experts, key, value)?,
                "used" => set(&mut moe.used, key, value)?,
                "width" => set(&mut moe.width, key, value)?,
                "shared_width" => set(&mut moe.shared_width, key, value)?,
                "balance" => set(&mut moe.balance, key, value)?,
                _ => bail!(
                    "unknown key {key:?} — one of: experts, used, width, shared_width, balance"
                ),
            }
        }
        Ok(moe)
    }

    /// Takes every part `other` names, keeping the rest.
    pub fn update(&mut self, other: &Moe) {
        self.experts = other.experts.or(self.experts);
        self.used = other.used.or(self.used);
        self.width = other.width.or(self.width);
        self.shared_width = other.shared_width.or(self.shared_width);
        self.balance = other.balance.or(self.balance);
    }

    /// `size` with this mixture, or why it cannot be one.
    pub fn applied_to(&self, size: &Size) -> Result<Size> {
        let size = Size {
            experts: self.experts.unwrap_or(size.experts),
            experts_used: self.used.unwrap_or(size.experts_used),
            expert_ffn: self.width.unwrap_or(size.expert_ffn),
            shared_ffn: self.shared_width.unwrap_or(size.shared_ffn),
            aux_coef: self.balance.unwrap_or(size.aux_coef),
            ..*size
        };
        if !(2..=MOST_EXPERTS).contains(&size.experts) {
            bail!(
                "moe: experts is {}, and has to be from 2 to {MOST_EXPERTS}",
                size.experts
            );
        }
        if !(1..=size.experts).contains(&size.experts_used) {
            bail!(
                "moe: used is {}, and has to be from 1 to the {} experts there are",
                size.experts_used,
                size.experts
            );
        }
        for (key, width) in [
            ("width", size.expert_ffn),
            ("shared_width", size.shared_ffn),
        ] {
            if width == 0 || !width.is_multiple_of(ROW_BLOCK) {
                bail!("moe: {key} is {width}, and has to be a multiple of {ROW_BLOCK}");
            }
        }
        if !size.aux_coef.is_finite() || size.aux_coef < 0.0 {
            bail!(
                "moe: balance is {}, and has to be zero or more",
                size.aux_coef
            );
        }
        Ok(size)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model4::{SIZES, size_named};

    fn shape(size: &Size) -> (usize, usize, usize, usize, f32) {
        (
            size.experts,
            size.experts_used,
            size.expert_ffn,
            size.shared_ffn,
            size.aux_coef,
        )
    }

    #[test]
    fn nothing_given_is_the_sizes_own_mixture() {
        for size in SIZES {
            let same = Moe::default().applied_to(size).unwrap();
            assert_eq!(shape(&same), shape(size), "{}", size.key);
        }
    }

    /// Every key reaches the part it names, from the file and from the
    /// command line alike.
    #[test]
    fn every_key_is_taken_in_both_forms() {
        let file: Moe = serde_json::from_str(
            r#"{"experts": 24, "used": 3, "width": 768, "shared_width": 1280, "balance": 0.02}"#,
        )
        .unwrap();
        let line =
            Moe::parse("experts=24, used=3,width=768,shared_width=1280,balance=0.02").unwrap();
        assert_eq!(file, line);
        let size = file.applied_to(size_named("smoke").unwrap()).unwrap();
        assert_eq!(shape(&size), (24, 3, 768, 1280, 0.02));
        assert_eq!((size.key, size.hidden, size.layers), ("smoke", 768, 8));
    }

    #[test]
    fn an_update_changes_only_what_it_names() {
        let mut moe = Moe::parse("experts=64,used=8").unwrap();
        moe.update(&Moe::parse("used=2,width=256").unwrap());
        assert_eq!(moe, Moe::parse("experts=64,used=2,width=256").unwrap());
    }

    #[test]
    fn what_cannot_be_a_mixture_is_refused_by_name() {
        for (text, why) in [
            ("experts=1", "experts is 1"),
            ("experts=513", "experts is 513"),
            ("used=0", "used is 0"),
            ("used=9", "from 1 to the 8 experts"),
            ("width=300", "width is 300"),
            ("width=0", "width is 0"),
            ("shared_width=100", "shared_width is 100"),
            ("balance=-1", "balance is -1"),
            ("balance=nan", "balance is NaN"),
        ] {
            let tiny = size_named("tiny").unwrap();
            let err = Moe::parse(text).unwrap().applied_to(tiny).unwrap_err();
            assert!(err.to_string().contains(why), "{text}: {err}");
        }
        for (text, why) in [
            ("", "not KEY=VALUE"),
            ("16", "not KEY=VALUE"),
            ("expert=16", "unknown key \"expert\""),
            ("experts=many", "experts=many"),
            ("used=2,used=3", "used is given twice"),
        ] {
            let err = Moe::parse(text).unwrap_err().to_string();
            assert!(err.contains(why), "{text}: {err}");
        }
        assert!(serde_json::from_str::<Moe>(r#"{"expert": 4}"#).is_err());
    }
}
