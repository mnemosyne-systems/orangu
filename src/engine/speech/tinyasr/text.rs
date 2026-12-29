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

//! TinyASR's tokens as text.

/// Stands for the space before a word.
const WORD: char = '▁';

/// What a token writes: nothing for a special one (`<unk>`), and the piece
/// for a language's copy of a shared one (`<dup:en:,>`).
pub fn token_text(token: &str) -> &str {
    let Some(inner) = token.strip_prefix('<').and_then(|t| t.strip_suffix('>')) else {
        return token;
    };
    match inner.strip_prefix("dup:").and_then(|t| t.split_once(':')) {
        Some((_, piece)) => token_text(piece),
        None => "",
    }
}

/// An utterance's tokens as a sentence: quotes that do not pair up and
/// punctuation left hanging removed, the first letter a capital, and, with
/// `full_stop`, a full stop where the model wrote no ending. Empty when no
/// letter or digit is left.
pub fn sentence(vocabulary: &[String], tokens: &[u32], full_stop: bool) -> String {
    let mut text: String = tokens
        .iter()
        .filter_map(|&id| vocabulary.get(id as usize))
        .map(|t| token_text(t))
        .collect();
    text = text.replace(WORD, " ").replace('"', "");
    if text.matches('«').count() != text.matches('»').count() {
        text = text.replace(['«', '»'], "");
    }
    let text = text
        .trim_start()
        .trim_end_matches([' ', ',', ':', ';', '—', '-']);
    if !text.contains(char::is_alphanumeric) {
        return String::new();
    }
    let mut chars = text.chars();
    let mut out: String = chars
        .next()
        .into_iter()
        .flat_map(char::to_uppercase)
        .collect();
    out.push_str(chars.as_str());
    if full_stop && !out.ends_with(['.', '?', '!', '…']) {
        out.push('.');
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn say(pieces: &[&str], full_stop: bool) -> String {
        let vocabulary: Vec<String> = pieces.iter().map(|p| p.to_string()).collect();
        let ids: Vec<u32> = (0..pieces.len() as u32).collect();
        sentence(&vocabulary, &ids, full_stop)
    }

    #[test]
    fn special_tokens_write_nothing_and_copies_their_piece() {
        assert_eq!(token_text("▁the"), "▁the");
        assert_eq!(token_text("<unk>"), "");
        assert_eq!(token_text("<dup:en:,>"), ",");
        assert_eq!(token_text("<dup:en::>"), ":");
        assert_eq!(token_text("<dup:ru:<unk>>"), "");
        assert_eq!(token_text("<"), "<");
    }

    #[test]
    fn a_sentence_is_capitalised_and_closed() {
        assert_eq!(say(&["▁привет", ",", "▁мир"], true), "Привет, мир.");
        assert_eq!(say(&["▁really", "?"], true), "Really?");
        assert_eq!(say(&["▁wait", ",", "▁—"], true), "Wait.");
        assert_eq!(say(&["▁wait", ","], false), "Wait");
        assert_eq!(say(&["▁«", "да"], false), "Да");
        assert_eq!(say(&["▁«", "да", "»"], false), "«да»");
        assert_eq!(say(&[".", "<unk>"], true), "");
    }
}
