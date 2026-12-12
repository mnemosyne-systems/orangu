//! Stored responses: one JSON file per response under `api_data/responses`,
//! holding the response object, the input items it was given, and the whole
//! conversation so far — what a later `previous_response_id` continues.

use serde_json::Value;
use std::path::{Path, PathBuf};

pub(super) struct Store {
    dir: PathBuf,
}

/// Whether `id` is one this server could have issued, which also keeps it
/// from naming any other path.
pub(super) fn valid_id(id: &str) -> bool {
    id.strip_prefix("resp_")
        .is_some_and(|rest| !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_alphanumeric()))
}

pub(super) fn new_id(prefix: &str) -> String {
    format!("{prefix}{}", uuid::Uuid::new_v4().simple())
}

impl Store {
    pub(super) fn at(api_data: &Path) -> Self {
        Self {
            dir: api_data.join("responses"),
        }
    }

    fn path(&self, id: &str) -> PathBuf {
        self.dir.join(format!("{id}.json"))
    }

    /// Whether the record exists, without reading it.
    pub(super) fn has(&self, id: &str) -> bool {
        valid_id(id) && self.path(id).is_file()
    }

    pub(super) fn get(&self, id: &str) -> Option<Value> {
        if !valid_id(id) {
            return None;
        }
        let text = std::fs::read_to_string(self.path(id)).ok()?;
        serde_json::from_str(&text).ok()
    }

    pub(super) fn put(&self, id: &str, record: &Value) -> std::io::Result<()> {
        std::fs::create_dir_all(&self.dir)?;
        let tmp = self.dir.join(format!(".{id}.tmp"));
        std::fs::write(&tmp, serde_json::to_vec(record).unwrap_or_default())?;
        std::fs::rename(tmp, self.path(id))
    }

    /// Whether there was a response to delete.
    pub(super) fn delete(&self, id: &str) -> bool {
        valid_id(id) && std::fs::remove_file(self.path(id)).is_ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn put_get_delete() {
        let dir = std::env::temp_dir().join(new_id("orangu-responses-"));
        let store = Store::at(&dir);
        let id = new_id("resp_");
        assert!(store.get(&id).is_none());
        store.put(&id, &json!({"id": id})).unwrap();
        assert!(store.has(&id));
        assert_eq!(store.get(&id).unwrap()["id"], id);
        assert!(store.delete(&id));
        assert!(!store.delete(&id));
        assert!(store.get(&id).is_none());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn ids_that_name_other_paths_are_refused() {
        assert!(!valid_id("resp_../x"));
        assert!(!valid_id("resp_"));
        assert!(!valid_id("msg_abc"));
        assert!(valid_id("resp_abc123"));
    }
}
