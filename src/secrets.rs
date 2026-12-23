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

//! Secrets that stand encrypted in the configuration, and the key they are
//! encrypted with, which is a file of its own.
//!
//! This keeps a secret out of a configuration that is shared, backed up or
//! committed. It keeps nothing from whoever can read the files of the
//! server's user, since the server itself must be able to read the secret.

use std::io::ErrorKind;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow, bail};
use aws_lc_rs::aead::{AES_256_GCM, Aad, NONCE_LEN, Nonce, RandomizedNonceKey};
use base64::Engine as _;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;

/// What an encrypted secret starts with. All of it can stand in a URL.
pub const PREFIX: &str = "enc-v1-";

/// A secret is filled up with zeros to a multiple of this, so that its length
/// does not show.
const BLOCK: usize = 32;

pub type Key = [u8; 32];

/// Where the key is: `~/.orangu/server/secrets.key`.
pub fn key_path() -> Result<PathBuf> {
    Ok(home::home_dir()
        .context("failed to resolve home directory")?
        .join(".orangu/server/secrets.key"))
}

/// The key at `path`, which must be there and be its owner's alone.
pub fn load_key(path: &Path) -> Result<Key> {
    let shown = path.display();
    if !path.exists() {
        bail!(
            "the key {shown} is not there: copy it from where the secret was encrypted, or \
             encrypt the secret again"
        );
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        let mode = std::fs::metadata(path)?.permissions().mode();
        if mode & 0o077 != 0 {
            bail!("the key {shown} is open to other users: run chmod 600 on it");
        }
    }
    read_key(path)
}

fn read_key(path: &Path) -> Result<Key> {
    let shown = path.display();
    std::fs::read(path)
        .with_context(|| format!("failed to read {shown}"))?
        .try_into()
        .map_err(|_| anyhow!("{shown} does not hold a key"))
}

/// Makes a new key at `path`, unless a file is there, and reads what is.
pub fn load_or_create_key(path: &Path) -> Result<Key> {
    use std::io::Write as _;

    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)
            .with_context(|| format!("failed to create {}", dir.display()))?;
    }
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        options.mode(0o600);
    }
    match options.open(path) {
        Ok(mut file) => file
            .write_all(&rand::random::<Key>())
            .with_context(|| format!("failed to write {}", path.display()))?,
        Err(err) if err.kind() == ErrorKind::AlreadyExists => {}
        Err(err) => return Err(err).context(format!("failed to write {}", path.display())),
    }
    read_key(path)
}

/// `secret` as the configuration holds it. It can be read back with the same
/// key and the same `purpose` only.
pub fn encrypt(key: &Key, purpose: &str, secret: &str) -> Result<String> {
    let mut bytes = secret.as_bytes().to_vec();
    if bytes.is_empty() || bytes.contains(&0) {
        bail!("a secret cannot be empty or hold a zero byte");
    }
    bytes.resize(bytes.len().next_multiple_of(BLOCK), 0);
    let nonce = cipher(key)?
        .seal_in_place_append_tag(Aad::from(purpose), &mut bytes)
        .map_err(|_| anyhow!("the secret could not be encrypted"))?;
    let mut out = nonce.as_ref().to_vec();
    out.append(&mut bytes);
    Ok(format!("{PREFIX}{}", URL_SAFE_NO_PAD.encode(out)))
}

/// What [`encrypt`] was given, or nothing when `text`, the key or the purpose
/// is another.
pub fn decrypt(key: &Key, purpose: &str, text: &str) -> Option<String> {
    let mut bytes = URL_SAFE_NO_PAD.decode(text.strip_prefix(PREFIX)?).ok()?;
    let (nonce, sealed) = bytes.split_at_mut_checked(NONCE_LEN)?;
    let nonce = Nonce::try_assume_unique_for_key(nonce).ok()?;
    let secret = cipher(key)
        .ok()?
        .open_in_place(nonce, Aad::from(purpose), sealed)
        .ok()?;
    let secret = std::str::from_utf8(secret).ok()?;
    Some(secret.trim_end_matches('\0').to_string())
}

fn cipher(key: &Key) -> Result<RandomizedNonceKey> {
    RandomizedNonceKey::new(&AES_256_GCM, key).map_err(|_| anyhow!("not an encryption key"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_secret_is_read_back_with_its_key_and_purpose_only() {
        let key = [7; 32];
        for secret in ["pw", "p@ss:w/rd ü", &"x".repeat(BLOCK), &"y".repeat(200)] {
            let text = encrypt(&key, "a", secret).unwrap();
            assert_eq!(decrypt(&key, "a", &text).as_deref(), Some(secret));
            assert_eq!(decrypt(&key, "b", &text), None);
            assert_eq!(decrypt(&[8; 32], "a", &text), None);
            assert!(
                text.chars()
                    .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
            );
        }
        let (one, two) = (encrypt(&key, "a", "pw"), encrypt(&key, "a", "longer-one"));
        let (one, two) = (one.unwrap(), two.unwrap());
        assert_ne!(one, encrypt(&key, "a", "pw").unwrap());
        assert_eq!(one.len(), two.len());
        for broken in [
            "",
            "pw",
            PREFIX,
            "enc-v1-AAAA",
            "enc-v1-%%",
            &one[..one.len() - 2],
        ] {
            assert_eq!(decrypt(&key, "a", broken), None, "{broken}");
        }
        assert!(encrypt(&key, "a", "").is_err());
        assert!(encrypt(&key, "a", "a\0").is_err());
    }

    #[test]
    fn the_key_is_made_once_and_only_its_owner_can_read_it() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("deeper/secrets.key");
        let absent = load_key(&path).unwrap_err().to_string();
        assert!(absent.contains("is not there"), "{absent}");
        let key = load_or_create_key(&path).unwrap();
        assert_eq!(load_or_create_key(&path).unwrap(), key);
        assert_eq!(load_key(&path).unwrap(), key);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            let set = |mode| std::fs::set_permissions(&path, std::fs::Permissions::from_mode(mode));
            let mode = std::fs::metadata(&path).unwrap().permissions().mode();
            assert_eq!(mode & 0o777, 0o600);
            set(0o640).unwrap();
            let open = load_key(&path).unwrap_err().to_string();
            assert!(open.contains("chmod 600"), "{open}");
            set(0o600).unwrap();
        }
        std::fs::write(&path, b"short").unwrap();
        assert!(load_or_create_key(&path).is_err());
    }
}
