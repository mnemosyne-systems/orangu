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

//! What the terminal client and the web console share for speech: language
//! codes, the text of an answer that is read aloud, and WAV files.

use markdown::{ParseOptions, mdast::Node, to_mdast};

/// ISO 639-1.
const LANGUAGES: &str = "\
aa Afar;ab Abkhazian;ae Avestan;af Afrikaans;ak Akan;am Amharic;an Aragonese;ar Arabic;\
as Assamese;av Avaric;ay Aymara;az Azerbaijani;ba Bashkir;be Belarusian;bg Bulgarian;\
bi Bislama;bm Bambara;bn Bengali;bo Tibetan;br Breton;bs Bosnian;ca Catalan;ce Chechen;\
ch Chamorro;co Corsican;cr Cree;cs Czech;cu Church Slavonic;cv Chuvash;cy Welsh;da Danish;\
de German;dv Divehi;dz Dzongkha;ee Ewe;el Greek;en English;eo Esperanto;es Spanish;\
et Estonian;eu Basque;fa Persian;ff Fulah;fi Finnish;fj Fijian;fo Faroese;fr French;\
fy Western Frisian;ga Irish;gd Scottish Gaelic;gl Galician;gn Guarani;gu Gujarati;gv Manx;\
ha Hausa;he Hebrew;hi Hindi;ho Hiri Motu;hr Croatian;ht Haitian Creole;hu Hungarian;\
hy Armenian;hz Herero;ia Interlingua;id Indonesian;ie Interlingue;ig Igbo;ii Sichuan Yi;\
ik Inupiaq;io Ido;is Icelandic;it Italian;iu Inuktitut;ja Japanese;jv Javanese;ka Georgian;\
kg Kongo;ki Kikuyu;kj Kuanyama;kk Kazakh;kl Greenlandic;km Khmer;kn Kannada;ko Korean;\
kr Kanuri;ks Kashmiri;ku Kurdish;kv Komi;kw Cornish;ky Kyrgyz;la Latin;lb Luxembourgish;\
lg Ganda;li Limburgish;ln Lingala;lo Lao;lt Lithuanian;lu Luba-Katanga;lv Latvian;\
mg Malagasy;mh Marshallese;mi Maori;mk Macedonian;ml Malayalam;mn Mongolian;mr Marathi;\
ms Malay;mt Maltese;my Burmese;na Nauru;nb Norwegian Bokmal;nd North Ndebele;ne Nepali;\
ng Ndonga;nl Dutch;nn Norwegian Nynorsk;no Norwegian;nr South Ndebele;nv Navajo;ny Chichewa;\
oc Occitan;oj Ojibwa;om Oromo;or Odia;os Ossetian;pa Punjabi;pi Pali;pl Polish;ps Pashto;\
pt Portuguese;qu Quechua;rm Romansh;rn Rundi;ro Romanian;ru Russian;rw Kinyarwanda;\
sa Sanskrit;sc Sardinian;sd Sindhi;se Northern Sami;sg Sango;si Sinhala;sk Slovak;\
sl Slovenian;sm Samoan;sn Shona;so Somali;sq Albanian;sr Serbian;ss Swati;\
st Southern Sotho;su Sundanese;sv Swedish;sw Swahili;ta Tamil;te Telugu;tg Tajik;th Thai;\
ti Tigrinya;tk Turkmen;tl Tagalog;tn Tswana;to Tongan;tr Turkish;ts Tsonga;tt Tatar;tw Twi;\
ty Tahitian;ug Uyghur;uk Ukrainian;ur Urdu;uz Uzbek;ve Venda;vi Vietnamese;vo Volapuk;\
wa Walloon;wo Wolof;xh Xhosa;yi Yiddish;yo Yoruba;za Zhuang;zh Chinese;zu Zulu";

/// The languages Qwen3-TTS speaks.
pub const SPOKEN: &[&str] = &["zh", "en", "fr", "de", "it", "ja", "ko", "pt", "ru", "es"];

/// Every ISO 639-1 code with its English name.
pub fn languages() -> impl Iterator<Item = (&'static str, &'static str)> {
    LANGUAGES.split(';').filter_map(|l| l.split_once(' '))
}

pub fn language_name(code: &str) -> Option<&'static str> {
    languages().find(|(c, _)| *c == code).map(|(_, name)| name)
}

/// Marks the line as orangu's own: a prompt may end with "Answer in French."
/// of its user's.
const REPLY_LINE_END: &str = " (orangu's `reply_language`).";

/// The system prompt line that asks for answers in `code`.
pub fn reply_line(code: &str) -> Option<String> {
    language_name(code).map(|name| format!("Answer in {name}{REPLY_LINE_END}"))
}

/// `prompt` ending with the line for `code`, in place of one it ended with.
pub fn with_reply_line(prompt: &str, code: Option<&str>) -> String {
    let base = match prompt.rsplit_once('\n') {
        Some((head, last)) if is_reply_line(last) => head.trim_end(),
        None if is_reply_line(prompt) => "",
        _ => prompt,
    };
    match code.and_then(reply_line) {
        Some(line) if base.is_empty() => line,
        Some(line) => format!("{base}\n\n{line}"),
        None => base.to_string(),
    }
}

fn is_reply_line(line: &str) -> bool {
    line.strip_prefix("Answer in ")
        .and_then(|rest| rest.strip_suffix(REPLY_LINE_END))
        .is_some_and(|name| languages().any(|(_, n)| n == name))
}

/// Why `text`, meant to be in `language`, cannot be read aloud.
pub fn unspoken_reason(language: Option<&str>, text: &str) -> Option<String> {
    if !text.chars().any(char::is_alphanumeric) {
        return Some("the answer has no text to read aloud".to_string());
    }
    if let Some(code) = language
        && !SPOKEN.contains(&code)
    {
        let name = language_name(code).unwrap_or(code);
        return Some(format!("the speech model does not speak {name}"));
    }
    let letters = text.chars().filter(|c| c.is_alphabetic()).count();
    let readable = text.chars().filter(|c| readable_letter(*c)).count();
    (letters > 0 && readable * 2 < letters)
        .then(|| "the speech model does not speak the answer's language".to_string())
}

/// A letter of a script that one of [`SPOKEN`] is written in.
fn readable_letter(c: char) -> bool {
    c.is_alphabetic()
        && matches!(c as u32,
            0x41..=0x24F | 0x400..=0x52F | 0x1100..=0x11FF | 0x1E00..=0x1EFF
            | 0x3005..=0x30FF | 0x3130..=0x318F | 0x31F0..=0x31FF | 0x3400..=0x9FFF
            | 0xAC00..=0xD7AF | 0xF900..=0xFAFF | 0xFF21..=0xFF9F | 0x20000..=0x323AF)
}

/// The prose of a markdown answer: no code blocks, tables' rules, links'
/// addresses, pictures or markup.
pub fn spoken_text(markdown: &str) -> String {
    let mut out = String::new();
    match to_mdast(markdown, &ParseOptions::gfm()) {
        Ok(root) => collect(&root, &mut out),
        Err(_) => out.push_str(markdown),
    }
    let lines: Vec<String> = out
        .lines()
        .map(|line| line.split_whitespace().collect::<Vec<_>>().join(" "))
        .filter(|line| line.chars().any(char::is_alphanumeric))
        .collect();
    lines.join("\n")
}

fn collect(node: &Node, out: &mut String) {
    match node {
        Node::Text(text) => out.push_str(&text.value),
        Node::InlineCode(code) => out.push_str(&code.value),
        Node::InlineMath(math) => out.push_str(&math.value),
        Node::Break(_) => out.push(' '),
        Node::Link(link) => {
            let mut label = String::new();
            link.children.iter().for_each(|c| collect(c, &mut label));
            if !label.contains("://") {
                out.push_str(&label);
            }
        }
        Node::Code(_)
        | Node::Math(_)
        | Node::Html(_)
        | Node::Image(_)
        | Node::ImageReference(_)
        | Node::Definition(_)
        | Node::FootnoteDefinition(_)
        | Node::FootnoteReference(_) => {}
        _ => {
            let children = node.children().map(Vec::as_slice).unwrap_or_default();
            for (i, child) in children.iter().enumerate() {
                if i > 0 && matches!(child, Node::TableCell(_)) {
                    out.push_str(", ");
                }
                collect(child, out);
            }
            if matches!(
                node,
                Node::Paragraph(_) | Node::Heading(_) | Node::TableRow(_)
            ) {
                out.push('\n');
            }
        }
    }
}

/// A 16-bit mono WAV file.
pub fn wav(samples: &[i16], sample_rate: u32) -> Vec<u8> {
    let data = samples.len() as u32 * 2;
    let mut out = Vec::with_capacity(44 + data as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&(sample_rate * 2).to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data.to_le_bytes());
    for sample in samples {
        out.extend_from_slice(&sample.to_le_bytes());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_language_table_is_complete_and_sorted() {
        let codes: Vec<&str> = languages().map(|(code, _)| code).collect();
        assert_eq!(codes.len(), LANGUAGES.split(';').count());
        assert!(codes.iter().all(|c| c.len() == 2));
        assert!(codes.windows(2).all(|w| w[0] < w[1]));
        assert!(SPOKEN.iter().all(|c| codes.contains(c)));
        assert_eq!(language_name("es"), Some("Spanish"));
        assert_eq!(language_name("xx"), None);
    }

    #[test]
    fn the_reply_line_is_added_once_replaced_and_removed() {
        let spanish = with_reply_line("Be brief.", Some("es"));
        assert_eq!(
            spanish,
            "Be brief.\n\nAnswer in Spanish (orangu's `reply_language`)."
        );
        assert_eq!(with_reply_line(&spanish, Some("es")), spanish);
        assert_eq!(
            with_reply_line(&spanish, Some("de")),
            "Be brief.\n\nAnswer in German (orangu's `reply_language`)."
        );
        assert_eq!(with_reply_line(&spanish, None), "Be brief.");
        assert_eq!(with_reply_line("", Some("fr")), reply_line("fr").unwrap());
    }

    #[test]
    fn a_line_the_user_wrote_stays() {
        let own = "Be brief.\nAnswer in French.";
        assert_eq!(with_reply_line(own, None), own);
        let asked = with_reply_line(own, Some("es"));
        assert!(asked.starts_with(own));
        assert_eq!(with_reply_line(&asked, None), own);
    }

    #[test]
    fn markdown_is_stripped_to_its_prose() {
        let text = spoken_text(
            "# Hello *World*\n\nRun `cargo test`, see [the docs](https://example.com/a) or \
             https://example.com/b.\n\n```rust\nfn main() {}\n```\n\n- one\n- **two**\n\n\
             | a | b |\n|---|---|\n| 1 | 2 |\n\n![plot](x.png)\n\n---\n\nDone.",
        );
        assert_eq!(
            text,
            "Hello World\nRun cargo test, see the docs or .\none\ntwo\na, b\n1, 2\nDone."
        );
        assert_eq!(spoken_text("```\nlet x = 1;\n```"), "");
    }

    #[test]
    fn what_the_model_cannot_speak_is_explained() {
        assert_eq!(unspoken_reason(Some("es"), "Hola"), None);
        assert_eq!(unspoken_reason(None, "Hello"), None);
        assert_eq!(
            unspoken_reason(None, "Привет, 你好, こんにちは, 안녕"),
            None
        );
        assert!(
            unspoken_reason(Some("ar"), "مرحبا")
                .unwrap()
                .contains("Arabic")
        );
        assert!(unspoken_reason(Some("pl"), "Witaj").is_some());
        assert!(unspoken_reason(None, "مرحبا بالعالم").is_some());
        assert!(unspoken_reason(None, "").is_some());
    }

    #[test]
    fn a_wav_has_a_44_byte_header_and_its_samples() {
        let bytes = wav(&[0, 1, -1], 16000);
        assert_eq!(&bytes[..4], b"RIFF");
        assert_eq!(u32::from_le_bytes(bytes[4..8].try_into().unwrap()), 42);
        assert_eq!(&bytes[8..16], b"WAVEfmt ");
        assert_eq!(u32::from_le_bytes(bytes[24..28].try_into().unwrap()), 16000);
        assert_eq!(u32::from_le_bytes(bytes[40..44].try_into().unwrap()), 6);
        assert_eq!(&bytes[44..], &[0, 0, 1, 0, 0xff, 0xff]);
    }
}
