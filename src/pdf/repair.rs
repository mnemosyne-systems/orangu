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

//! Content streams made safe for `pdf_extract` before it reads them.
//!
//! `pdf_extract` trusts a content stream. It indexes an operator's operands
//! without checking that they are there and unwraps their types, so a `cs`
//! with no operand or a `Tj` whose operand is not a string panics. It
//! looks up the names a stream uses (`Do`, `gs`, `Tf`, `cs`) and panics
//! on one its resources lack. And it runs `Do` on any XObject, reading an
//! image's pixels as though they were operators; whatever those happen to
//! parse as then panics, and a form that draws itself recurses until the
//! stack runs out. One such page panics, and every page of the document
//! read beside it is lost with it.
//!
//! Each page is walked here as the extractor walks it: its content with
//! its resources, then every form a `Do` reaches, with the form's own
//! resources or else the ones it was drawn from. An operator the extractor
//! would panic on is dropped, which is what a viewer does with it. A `Do`
//! stays only when it names a form that is not already being drawn.
//! Colour operators lose operands that are not numbers, since the
//! extractor reads a colour as numbers whatever colour space it believes
//! is current, and colour does not change text. A stream that does not
//! decode at all is emptied, since the extractor unwraps its decoding too.

use std::collections::{HashMap, HashSet};

use pdf_extract::content::{Content, Operation};
use pdf_extract::{Dictionary, Document, Object, ObjectId, Stream};

/// What one operand has to be.
#[derive(Clone, Copy)]
enum Want {
    Number,
    Name,
    Text,
    Array,
}

/// The operands `pdf_extract` reads of `operator`, in order: `None` for an
/// operator it reads none of, or does not handle.
fn wanted(operator: &str) -> Option<&'static [Want]> {
    use Want::*;
    Some(match operator {
        "cm" | "Tm" | "c" => &[Number; 6],
        "v" | "y" | "re" => &[Number; 4],
        "Td" | "TD" | "m" | "l" => &[Number; 2],
        "Tc" | "Tw" | "Tz" | "TL" | "Ts" | "w" => &[Number],
        "CS" | "cs" | "gs" | "Do" => &[Name],
        "Tf" => &[Name, Number],
        "Tj" => &[Text],
        "TJ" => &[Array],
        _ => return None,
    })
}

fn is_number(operand: &Object) -> bool {
    matches!(operand, Object::Integer(_) | Object::Real(_))
}

fn fits(operand: &Object, want: Want) -> bool {
    match want {
        Want::Number => is_number(operand),
        Want::Name => matches!(operand, Object::Name(_)),
        Want::Text => matches!(operand, Object::String(..)),
        Want::Array => matches!(operand, Object::Array(_)),
    }
}

fn is_colour(operator: &str) -> bool {
    matches!(operator, "SC" | "SCN" | "sc" | "scn")
}

/// `object`, through a reference if it is one.
fn deref<'a>(document: &'a Document, object: &'a Object) -> Option<&'a Object> {
    match object {
        Object::Reference(id) => document.get_object(*id).ok(),
        _ => Some(object),
    }
}

fn dictionary<'a>(document: &'a Document, object: &'a Object) -> Option<&'a Dictionary> {
    match deref(document, object)? {
        Object::Dictionary(dict) => Some(dict),
        _ => None,
    }
}

/// What `name` stands for in the `kind` dictionary of `resources`.
fn resource<'a>(
    document: &'a Document,
    resources: &'a Dictionary,
    kind: &[u8],
    name: &[u8],
) -> Option<&'a Object> {
    let names = dictionary(document, resources.get(kind).ok()?)?;
    deref(document, names.get(name).ok()?)
}

/// A page's resources, inherited from the page tree as the extractor
/// inherits them.
fn page_resources(document: &Document, page: ObjectId) -> Option<&Dictionary> {
    let mut node = document.get_dictionary(page).ok()?;
    for _ in 0..64 {
        if let Some(resources) = node
            .get(b"Resources")
            .ok()
            .and_then(|r| dictionary(document, r))
        {
            return Some(resources);
        }
        node = document
            .get_dictionary(node.get(b"Parent").ok()?.as_reference().ok()?)
            .ok()?;
    }
    None
}

/// The bytes of a stream as the extractor reads them: decompressed when it
/// can be, as stored otherwise.
fn stream_bytes(stream: &Stream) -> Vec<u8> {
    if stream.filters().is_ok() {
        stream
            .decompressed_content()
            .unwrap_or_else(|_| stream.content.clone())
    } else {
        stream.content.clone()
    }
}

/// One page's walk: the forms already checked with the resources they were
/// checked with, the forms being drawn, and the forms that need rewriting.
struct Walk<'a> {
    document: &'a Document,
    checked: HashSet<(ObjectId, *const Dictionary)>,
    drawing: Vec<ObjectId>,
    forms: Vec<(ObjectId, Vec<u8>)>,
}

impl<'a> Walk<'a> {
    fn new(document: &'a Document) -> Self {
        Walk {
            document,
            checked: HashSet::new(),
            drawing: Vec::new(),
            forms: Vec::new(),
        }
    }

    /// The form `name` stands for, if it is one the extractor can draw from
    /// here: a form, not an image, and not one already being drawn.
    fn form(&self, resources: &'a Dictionary, name: &[u8]) -> Option<(ObjectId, &'a Stream)> {
        let names = dictionary(self.document, resources.get(b"XObject").ok()?)?;
        let id = names.get(name).ok()?.as_reference().ok()?;
        let Object::Stream(stream) = self.document.get_object(id).ok()? else {
            return None;
        };
        let subtype = stream.dict.get(b"Subtype").ok()?.as_name().ok()?;
        (subtype == b"Form" && !self.drawing.contains(&id)).then_some((id, stream))
    }

    /// Whether the extractor reads `operation` under `resources` without
    /// panicking. Colour operators are judged by their operator alone:
    /// [`Self::stream`] keeps their numbers.
    fn readable(&self, operation: &Operation, resources: Option<&'a Dictionary>) -> bool {
        if let Some(wants) = wanted(&operation.operator) {
            // The 6-operand matrices are asserted to have exactly six; the
            // others are only read up to their count, but a well-formed
            // stream has exactly that many anyway.
            let shaped = operation.operands.len() == wants.len()
                && operation
                    .operands
                    .iter()
                    .zip(wants)
                    .all(|(o, &w)| fits(o, w));
            if !shaped {
                return false;
            }
        }
        let name = || operation.operands[0].as_name().unwrap_or_default();
        let named = |kind: &[u8]| {
            resources
                .and_then(|r| resource(self.document, r, kind, name()))
                .is_some_and(|o| matches!(o, Object::Dictionary(_)))
        };
        match operation.operator.as_str() {
            "Do" => resources.is_some_and(|r| self.form(r, name()).is_some()),
            "gs" => named(b"ExtGState"),
            "Tf" => named(b"Font"),
            "CS" | "cs" => {
                matches!(
                    name(),
                    b"DeviceGray" | b"DeviceRGB" | b"DeviceCMYK" | b"Pattern"
                ) || resources
                    .and_then(|r| resource(self.document, r, b"ColorSpace", name()))
                    .is_some()
            }
            _ => true,
        }
    }

    /// `data` rewritten so the extractor can read it under `resources`, or
    /// `None` when it reads as it is. The forms it draws are walked too.
    fn stream(&mut self, data: &[u8], resources: Option<&'a Dictionary>) -> Option<Vec<u8>> {
        let Ok(content) = Content::decode(data) else {
            return Some(Vec::new());
        };
        let mut changed = false;
        let mut operations = Vec::with_capacity(content.operations.len());
        for mut operation in content.operations {
            if !self.readable(&operation, resources) {
                changed = true;
                continue;
            }
            if is_colour(&operation.operator) && !operation.operands.iter().all(is_number) {
                operation.operands.retain(is_number);
                changed = true;
            }
            if operation.operator == "Do"
                && let Some(resources) = resources
                && let Some((id, form)) = operation.operands[0]
                    .as_name()
                    .ok()
                    .and_then(|name| self.form(resources, name))
            {
                let inner = form
                    .dict
                    .get(b"Resources")
                    .ok()
                    .and_then(|r| dictionary(self.document, r))
                    .unwrap_or(resources);
                if self.checked.insert((id, inner as *const Dictionary)) {
                    self.drawing.push(id);
                    if let Some(fixed) = self.stream(&stream_bytes(form), Some(inner)) {
                        self.forms.push((id, fixed));
                    }
                    self.drawing.pop();
                }
            }
            operations.push(operation);
        }
        changed.then(|| Content { operations }.encode().unwrap_or_default())
    }
}

/// A page walked: the page, its content rewritten if it had to be, and the
/// forms it draws that had to be.
type Walked = (ObjectId, Option<Vec<u8>>, Vec<(ObjectId, Vec<u8>)>);

/// Rewrites, in `document`, every page's content and every form it draws
/// that the extractor would panic on. Returns how many streams were
/// rewritten.
pub fn content_streams(document: &mut Document) -> usize {
    use rayon::prelude::*;
    let pages: Vec<ObjectId> = document.get_pages().into_values().collect();
    // Walked side by side, as the pages are read; only the few that need
    // it are rewritten.
    let walked: Vec<Walked> = pages
        .into_par_iter()
        .filter_map(|page| {
            let data = document.get_page_content(page).ok()?;
            let mut walk = Walk::new(document);
            let fixed = walk.stream(&data, page_resources(document, page));
            (fixed.is_some() || !walk.forms.is_empty()).then_some((page, fixed, walk.forms))
        })
        .collect();
    // A form drawn under different resources on different pages could be
    // rewritten differently by each; the last one is kept.
    let mut forms: HashMap<ObjectId, Vec<u8>> = HashMap::new();
    let mut rewritten = 0;
    for (page, fixed, drawn) in walked {
        forms.extend(drawn);
        if let Some(fixed) = fixed {
            // A new stream of the page's own: the old ones may be shared
            // with pages that read fine as they are.
            let id = document.add_object(Stream::new(Dictionary::new(), fixed));
            if let Ok(Object::Dictionary(dict)) = document.get_object_mut(page) {
                dict.set("Contents", Object::Reference(id));
                rewritten += 1;
            }
        }
    }
    for (id, fixed) in forms {
        if let Ok(Object::Stream(stream)) = document.get_object_mut(id) {
            stream.set_plain_content(fixed);
            rewritten += 1;
        }
    }
    rewritten
}

#[cfg(test)]
mod tests {
    use super::*;
    use pdf_extract::dictionary;

    fn ops(data: &[u8]) -> Vec<(String, usize)> {
        Content::decode(data)
            .unwrap()
            .operations
            .into_iter()
            .map(|o| (o.operator, o.operands.len()))
            .collect()
    }

    /// A document whose resources hold font `F1`, an image `Im1` whose
    /// pixels parse as an operand-less `CS`, and a form `Fm1` holding
    /// `form`.
    fn document(form: &[u8]) -> (Document, Dictionary) {
        let mut document = Document::with_version("1.5");
        let font = document.add_object(dictionary! { "Type" => "Font" });
        let image = document.add_object(Stream::new(
            dictionary! { "Subtype" => "Image" },
            b"CS".to_vec(),
        ));
        let form = document.add_object(Stream::new(
            dictionary! { "Subtype" => "Form" },
            form.to_vec(),
        ));
        let resources = dictionary! {
            "Font" => dictionary! { "F1" => font },
            "XObject" => dictionary! { "Im1" => image, "Fm1" => form },
        };
        (document, resources)
    }

    fn walked(document: &Document, resources: &Dictionary, data: &[u8]) -> Option<Vec<u8>> {
        Walk::new(document).stream(data, Some(resources))
    }

    #[test]
    fn a_well_formed_stream_is_left_alone() {
        let (document, resources) = document(b"BT /F1 9 Tf (in a form) Tj ET");
        let data = b"BT /F1 12 Tf 72 700 Td (Hello) Tj [(a) -20 (b)] TJ ET 0 0 1 rg /Fm1 Do";
        assert!(walked(&document, &resources, data).is_none());
    }

    #[test]
    fn operators_missing_or_mistyped_operands_are_dropped() {
        let (document, resources) = document(b"");
        let data = b"cs /DeviceRGB cs BT /F1 12 Tf 72 Td /X 700 Td 1 Tj (ok) Tj ET 1 2 3 cm";
        let fixed = walked(&document, &resources, data).expect("rewritten");
        assert_eq!(
            ops(&fixed),
            vec![
                ("cs".into(), 1),
                ("BT".into(), 0),
                ("Tf".into(), 2),
                ("Tj".into(), 1),
                ("ET".into(), 0),
            ]
        );
    }

    #[test]
    fn names_the_resources_lack_are_dropped() {
        let (document, resources) = document(b"");
        let data = b"/F2 12 Tf /GS1 gs /CS0 cs /Nothing Do /F1 12 Tf";
        let fixed = walked(&document, &resources, data).expect("rewritten");
        assert_eq!(ops(&fixed), vec![("Tf".into(), 2)]);
    }

    #[test]
    fn an_image_is_not_drawn_as_content() {
        let (document, resources) = document(b"");
        let fixed = walked(&document, &resources, b"/Im1 Do /Fm1 Do").expect("rewritten");
        assert_eq!(ops(&fixed), vec![("Do".into(), 1)]);
    }

    #[test]
    fn a_form_is_walked_with_the_resources_it_is_drawn_from() {
        let (document, resources) = document(b"cs /F1 9 Tf");
        let mut walk = Walk::new(&document);
        assert!(walk.stream(b"/Fm1 Do", Some(&resources)).is_none());
        assert_eq!(walk.forms.len(), 1);
        assert_eq!(ops(&walk.forms[0].1), vec![("Tf".into(), 2)]);
    }

    #[test]
    fn a_form_that_draws_itself_is_not_drawn_again() {
        let (document, resources) = document(b"/Fm1 Do");
        let mut walk = Walk::new(&document);
        assert!(walk.stream(b"/Fm1 Do", Some(&resources)).is_none());
        assert_eq!(walk.forms.len(), 1);
        assert!(ops(&walk.forms[0].1).is_empty());
    }

    #[test]
    fn colours_keep_only_their_numbers() {
        let (document, resources) = document(b"");
        let fixed = walked(&document, &resources, b"0.5 /P1 scn 1 0 0 sc").expect("rewritten");
        assert_eq!(ops(&fixed), vec![("scn".into(), 1), ("sc".into(), 3)]);
    }
}
