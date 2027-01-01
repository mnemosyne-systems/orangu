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

//! Renders a [`history`](super::history) file as a standalone SVG: two charts,
//! prompt processing and token generation, each plotting **tokens/second
//! against context length** with one line per engine.
//!
//! Two charts rather than one panel per workload because the question the file
//! is kept to answer is how throughput behaves *as context grows* — whether a
//! curve is flat or falling away, and how far apart two engines are along it.
//! That is a shape, and a shape needs the workload on an axis, not spread
//! across facets. Prefill and decode stay separate because they are different
//! measurements that happen to share a unit.
//!
//! The y-axis is **logarithmic**. The engines on it differ by an order of
//! magnitude, so on a linear axis the slower one collapses onto the baseline
//! and its own shape — the thing being tracked — becomes unreadable. On a log
//! axis a constant ratio is a constant vertical distance, which is exactly how
//! "N× behind" should read.
//!
//! Only the **newest measurement date** in the file is drawn. The file keeps
//! every run — that is what it is for — but a chart of "how does throughput
//! behave as context grows" is answered by the current state, and overlaying
//! superseded runs on top of it just crowds the lines it is being read for.
//! Reach for the history by reading the file, or by pointing `--chart` at a
//! filtered copy of it.
//!
//! The output is a single self-contained file with no external references, so
//! it renders the same in a browser, in a Markdown preview and in a diff.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use crate::history::Record;

/// Categorical hues, assigned to labels in first-seen order and never cycled:
/// past the last slot a series is dropped from the chart rather than given a
/// colour another series already owns. `(light, dark)` steps of the same hue.
const SERIES_COLORS: [(&str, &str); 6] = [
    ("#2a78d6", "#3987e5"), // blue
    ("#eb6834", "#d95926"), // orange
    ("#1baf7a", "#199e70"), // aqua
    ("#eda100", "#c98500"), // yellow
    ("#e87ba4", "#d55181"), // magenta
    ("#4a3aa7", "#9085e9"), // violet
];

const WIDTH: f64 = 900.0;
const PANEL_H: f64 = 330.0;
const PAD_L: f64 = 64.0;
const PAD_R: f64 = 108.0; // room for the direct labels at each line's right end
const PAD_T: f64 = 34.0;
const PAD_B: f64 = 48.0;
/// One grid panel's width; a grid is this times its columns wide.
const GRID_PANEL_W: f64 = 480.0;
/// An overlay's one panel is this tall.
const OVERLAY_H: f64 = 560.0;
/// Shades an overlay tells a group's series apart by: how far each is mixed
/// towards the surface, the last series at full strength. Never cycled: past
/// the last a series is dropped, as with colours.
const SHADES: [&[f64]; 4] = [
    &[0.0],
    &[0.5, 0.0],
    &[0.6, 0.3, 0.0],
    &[0.65, 0.45, 0.25, 0.0],
];

/// One engine's curve on one chart: its rate at each context length, on one
/// measurement date.
struct Line {
    color_idx: usize,
    label: String,
    date: String,
    /// `(context length, tok/s)`, ascending by context.
    points: Vec<(u32, f64)>,
    /// The series' shade of its colour on an overlay, an index into
    /// [`SHADES`].
    shade: Option<usize>,
}

impl Line {
    /// The suffix of the `s`/`f` classes that colour it.
    fn class(&self) -> String {
        match self.shade {
            Some(k) => format!("{}t{k}", self.color_idx),
            None => self.color_idx.to_string(),
        }
    }
}

/// One of the two charts.
struct Chart {
    title: String,
    x_title: String,
    lines: Vec<Line>,
}

/// Render `records` to an SVG document.
///
/// Repeated measurements of the same series at the same context on the same
/// date collapse to their best, matching how a single run reports its own
/// repetitions: the chart is read for what a build can do, and a slower rerun
/// on the same day is the machine being busy, not the build regressing.
/// `scale` pins the tok/s axis instead of fitting it to the data.
///
/// Needed the moment a *pair* of charts is drawn — a "before" and an "after" as
/// two images rather than two lines. Each fitted to its own data, the two look
/// almost identical however far apart the numbers are, because each fills its
/// own frame: the reader compares shapes and the axis quietly rescales
/// underneath them. This is the same failure two flamegraphs have side by side,
/// and it has the same fix — make the two share a denominator.
///
/// Both panels take the same range, so a point at the same height means the
/// same rate whichever image it is in. `None` fits the axis to the data, which
/// is right for a single self-contained chart.
/// Axis labels. Defaulted to this tool's own units, overridable because the
/// history format is deliberately hand-editable and a two-series file is a
/// perfectly good way to plot something that is *not* a rate — but a chart that
/// says "tok/s" over data that is not tok/s is worse than no chart.
pub struct Labels {
    pub y: String,
    pub x: Option<String>,
    /// The modes to draw, or empty for every mode the file holds. A
    /// two-engine comparison records mechanism rows only one engine can
    /// report — expert re-reads, bytes per token — and a document comparing
    /// the two wants the panels both engines appear in.
    pub panels: Vec<String>,
    /// One panel per label group and mode, every panel on the same axes. A
    /// label's group is its text before the first ` · ` and its series the
    /// rest, so `--sweep` rows labelled `<model>` draw one panel per model
    /// with one line per arm. Each mode is a column.
    pub grid: bool,
    /// Every group and mode on one panel: a hue per group and mode, a shade
    /// of it per series.
    pub overlay: bool,
}

impl Default for Labels {
    fn default() -> Self {
        Labels {
            y: "tok/s (log)".to_string(),
            x: None,
            panels: Vec::new(),
            grid: false,
            overlay: false,
        }
    }
}

pub fn render_labelled(
    all_records: &[Record],
    subtitle: &str,
    scale: Option<(f64, f64)>,
    axes: Labels,
) -> String {
    // Current state only: the newest date present, per the module docs.
    let newest_date = all_records
        .iter()
        .map(|r| r.date.as_str())
        .max()
        .unwrap_or("");
    let mut records: Vec<Record> = all_records
        .iter()
        .filter(|r| r.date == newest_date)
        .cloned()
        .collect();
    // A series is a label — until the file holds rows from more than one
    // device, at which point a label is no longer an identity: the same model
    // measured on two cards writes rows that differ in nothing else, and
    // drawing them as one series turns a comparison into a trend. Folded into
    // the label here, once, so everything downstream keeps treating "the
    // label" as the series and nothing else has to know.
    //
    // Only when they actually differ (`devices_differ` ignores rows that name
    // no device), so a one-card machine's chart is unchanged and a file of
    // older rows does not get relabelled by the arrival of a newer one.
    // A grid or an overlay names the device in the group instead (see
    // `place`), so one series keeps one colour or one style throughout.
    let grouped = axes.grid || axes.overlay;
    let devices_differ = crate::history::devices_differ(&records);
    if devices_differ && !grouped {
        for r in &mut records {
            r.label = r.series(true);
        }
    }
    let records = &records[..];
    // A group measured on more than one device is two groups, told apart by
    // the device; one measured on one device keeps its plain name.
    let split = |r: &Record| -> (String, String) {
        let (group, series) = r.label.split_once(" · ").unwrap_or((&r.label, &r.label));
        (group.to_string(), series.to_string())
    };
    let mut group_devices: BTreeMap<String, Vec<Option<&str>>> = BTreeMap::new();
    if grouped {
        for r in records {
            let on = group_devices.entry(split(r).0).or_default();
            if !on.contains(&r.device.as_deref()) {
                on.push(r.device.as_deref());
            }
        }
    }
    // The panel a row is drawn on and the line it is drawn as.
    let place = |r: &Record| -> (String, String) {
        if grouped {
            let (group, series) = split(r);
            let group = if group_devices.get(&group).is_some_and(|d| d.len() > 1) {
                format!("{group} · {}", r.device.as_deref().unwrap_or("?"))
            } else {
                group
            };
            (group, series)
        } else {
            (String::new(), r.label.clone())
        }
    };
    // What a line's colour names, and on an overlay what its shade names.
    let mut labels: Vec<String> = Vec::new();
    let mut styles: Vec<String> = Vec::new();
    for r in records {
        let (group, series) = place(r);
        let (colour, style) = if axes.overlay {
            (group, series)
        } else {
            (series, String::new())
        };
        if !labels.contains(&colour) {
            labels.push(colour);
        }
        if axes.overlay && !styles.contains(&style) {
            styles.push(style);
        }
    }
    labels.truncate(SERIES_COLORS.len());
    styles.truncate(SHADES.len());
    // Every (hue, shade) an overlay draws, in the order the legend lists them.
    let mut shaded: Vec<(usize, usize)> = Vec::new();
    if axes.overlay {
        for r in records {
            let (group, series) = place(r);
            if let (Some(ci), Some(k)) = (
                labels.iter().position(|l| *l == group),
                styles.iter().position(|l| *l == series),
            ) && !shaded.contains(&(ci, k))
            {
                shaded.push((ci, k));
            }
        }
        shaded.sort_unstable();
    }

    // The storage panels describe the streaming regime — a model larger than
    // the page cache, read from disk on every token. When no row read a byte
    // from disk they have nothing to say, and two panels of zeros under a
    // comparison of two engines' throughput would be read as a difference
    // between them (only one engine reports the figure at all). A panel earns
    // its place only when it varies, so they are drawn only once something
    // was actually read.
    let mut io_rows = records
        .iter()
        .filter(|r| r.mode == "io_mb_per_token")
        .peekable();
    let nothing_read = io_rows.peek().is_some() && io_rows.all(|r| r.best == 0.0);

    let mut columns: Vec<(&str, Vec<Chart>)> = Vec::new();
    for (mode, title, x_title) in [
        (
            "pp",
            "Prefill — prompt processing",
            axes.x.as_deref().unwrap_or("prompt length (tokens)"),
        ),
        (
            "tg",
            "Decode — token generation",
            axes.x.as_deref().unwrap_or("context length (tokens)"),
        ),
        // `--decode-cpu`'s rows. A third mode rather than reusing `tg`, because
        // the unit is milliseconds of CPU per token and *lower is better* — put
        // on the same panel as a tok/s series it would read as a collapse.
        (
            "cpu",
            "Decode — CPU per generated token",
            axes.x.as_deref().unwrap_or("context depth (tokens)"),
        ),
        // `--curve`'s rows: decode rate against context, from one generation
        // bucketed by position. Same unit and same x-axis meaning as `tg`, and
        // deliberately still a separate panel — a bucket is a single-pass
        // instantaneous rate where a `tg` row is best-of-N, so the two are not
        // the same statistic and a reader must not be invited to compare their
        // heights directly.
        (
            "curve",
            "Decode — rate vs context (single pass)",
            axes.x.as_deref().unwrap_or("context length (tokens)"),
        ),
        // Its own panel rather than a series on the prefill one: an embedding
        // forward pass is prompt processing, but of a different model, and
        // plotting the two together would invite reading one as the other.
        (
            "embed",
            "Embeddings — forward pass",
            axes.x.as_deref().unwrap_or("prompt length (tokens)"),
        ),
        // Image generation is the diffusion transformer's rate — latent-token
        // passes per second over the denoising loop — against the picture's
        // side. Not tokens of text, and not one of the models above, so it
        // has a panel of its own.
        (
            "image",
            "Image — transformer, latent-token passes/s",
            axes.x.as_deref().unwrap_or("picture side (pixels)"),
        ),
        // The three mixture-of-experts mechanism panels (`super::moe`). Each
        // is a count rather than a rate, and none is in tokens/second, so
        // none can share a panel with the ones above — the whole reason they
        // exist is that a rate cannot express what they measure.
        //
        // Registered here in the same commit that first writes them: this
        // list is the only thing that decides whether a mode is drawn, and a
        // mode missing from it is filtered out below without a word, leaving
        // a panel with a legend and no plot. See
        // `a_mode_the_chart_does_not_know_about_is_silently_dropped`.
        (
            // Above 1.0 is redundant expert work: how many times the average
            // expert's weights were read within one layer call.
            "moe_union",
            "MoE — expert weight re-reads per layer call (1.0 = none)",
            axes.x.as_deref().unwrap_or("prompt length (tokens)"),
        ),
        (
            "moe_mb",
            "MoE — expert MB dequantized per token per layer",
            axes.x.as_deref().unwrap_or("prompt length (tokens)"),
        ),
        (
            // Lower is better, like `cpu` — and on its own panel for the same
            // reason.
            "moe_majflt",
            "Storage — major faults per repetition",
            axes.x.as_deref().unwrap_or("prompt length (tokens)"),
        ),
        (
            // Percent, not tok/s. Only present when the server was asked to
            // measure residency; the page cache's own rate until a tiered
            // store has one to compare against.
            "moe_hit",
            "Experts — resident when asked (%)",
            axes.x.as_deref().unwrap_or("prompt length (tokens)"),
        ),
        (
            // The one figure on a streamed model that is a **count** rather
            // than a rate: two runs of the same prompt read the same number
            // of bytes, while this rig's drive rate wanders far enough to
            // have reversed the sign of a real change. Lower is better, and
            // a value near the model's own size means the whole model was
            // read for every token.
            "io_mb_per_token",
            "Storage — MiB read from disk per token",
            axes.x.as_deref().unwrap_or("prompt length (tokens)"),
        ),
        (
            // Distinct from `moe_majflt`, which only exists on a model with
            // experts. This one is written for every model, which is the
            // point: a dense model larger than RAM is entirely an I/O
            // problem and has no expert rows at all.
            "io_majflt",
            "Storage — major faults per repetition (all models)",
            axes.x.as_deref().unwrap_or("prompt length (tokens)"),
        ),
        (
            // The only panel whose x-axis is not tokens: `n` is a read
            // request size in KiB. Hence the explicit label rather than the
            // shared fallback — an axis reading "prompt length" under a
            // block-size curve would be worse than none.
            "storage_mb_s",
            "Storage — read throughput against request size",
            "read request size (KiB)",
        ),
        (
            // `n` is a connection count, so the same explicit label.
            "download_mb_s",
            "Download — throughput against connections",
            "connections",
        ),
    ] {
        if nothing_read && mode.starts_with("io_") {
            continue;
        }
        if !axes.panels.is_empty() && !axes.panels.iter().any(|p| p == mode) {
            continue;
        }
        // `group -> (series, date) -> context -> best`, groups in first-seen order.
        type Series = BTreeMap<(usize, Option<usize>, String, String), BTreeMap<u32, f64>>;
        let mut groups: Vec<(String, Series)> = Vec::new();
        for r in records.iter().filter(|r| r.mode == mode) {
            let (group, series) = place(r);
            let colour = if axes.overlay { &group } else { &series };
            let Some(ci) = labels.iter().position(|l| l == colour) else {
                continue;
            };
            let shade = if axes.overlay {
                let Some(k) = styles.iter().position(|l| *l == series) else {
                    continue;
                };
                Some(k)
            } else {
                None
            };
            let series = if axes.overlay {
                format!("{group} · {series}")
            } else {
                series
            };
            let gi = match groups.iter().position(|(g, _)| *g == group) {
                Some(gi) => gi,
                None => {
                    groups.push((group, BTreeMap::new()));
                    groups.len() - 1
                }
            };
            let at = groups[gi]
                .1
                .entry((ci, shade, series, r.date.clone()))
                .or_default()
                .entry(r.n)
                .or_insert(r.best);
            if r.best > *at {
                *at = r.best;
            }
        }
        if groups.is_empty() {
            continue;
        }
        let panels = groups
            .into_iter()
            .map(|(group, by_series)| Chart {
                title: if axes.grid { group } else { title.to_string() },
                x_title: x_title.to_string(),
                lines: by_series
                    .into_iter()
                    .map(|((ci, shade, label, date), pts)| Line {
                        color_idx: ci,
                        label,
                        date,
                        points: pts.into_iter().collect(),
                        shade,
                    })
                    .collect(),
            })
            .collect();
        columns.push((title, panels));
    }

    // Stacked, every panel is a row of the one column; in a grid each mode is
    // a column of its own; an overlay is one panel holding every line.
    let columns: Vec<(&str, Vec<Chart>)> = if axes.grid {
        columns
    } else if axes.overlay {
        let title = columns
            .iter()
            .map(|(t, _)| *t)
            .collect::<Vec<_>>()
            .join(" · ");
        let x_title = columns
            .first()
            .and_then(|(_, c)| c.first())
            .map(|c| c.x_title.clone())
            .unwrap_or_default();
        let lines = columns
            .into_iter()
            .flat_map(|(_, c)| c)
            .flat_map(|c| c.lines)
            .collect();
        vec![(
            "",
            vec![Chart {
                title,
                x_title,
                lines,
            }],
        )]
    } else {
        vec![("", columns.into_iter().flat_map(|(_, c)| c).collect())]
    };
    let width = if axes.grid {
        GRID_PANEL_W * columns.len().max(1) as f64
    } else {
        WIDTH
    };
    let panel_h = if axes.overlay { OVERLAY_H } else { PANEL_H };
    // A grid's panels share one extent, so a height or a position means the
    // same in every panel. The floor drops a step below the slowest point, so
    // its line does not run along the bottom.
    let shared = grouped.then(|| {
        let e = Extent::of(
            columns
                .iter()
                .flat_map(|(_, c)| c)
                .flat_map(|c| &c.lines)
                .flat_map(|l| l.points.iter().copied()),
        );
        Extent {
            v_min: e.v_min * 0.9,
            ..e
        }
    });
    let panel_w = width / columns.len().max(1) as f64;
    let rows = columns.iter().map(|(_, c)| c.len()).max().unwrap_or(0);
    let column_head_h = if axes.grid { 22.0 } else { 0.0 };

    let head_h = 56.0;
    // Where each legend entry sits, worked out *before* the document is sized
    // because the legend's height depends on how many rows it takes.
    //
    // It used to be one row, laid out by accumulating x and never looking at
    // the canvas — which was fine while a series was called `orangu`. A device
    // column and a `--label` prefix make a matrix's series
    // `model-a · ORANGU_DEVICE=0 · api/some graphics card`, and four of those
    // reached x=1501 on a 900-wide canvas: one entry visible, three off the
    // edge, on a chart whose whole purpose was comparing the four.
    const LEGEND_ROW_H: f64 = 16.0;
    // `(class suffix, text)`: a colour per series, or on an overlay one per
    // line it draws.
    let entries: Vec<(String, String)> = if axes.overlay {
        shaded
            .iter()
            .map(|&(ci, k)| {
                (
                    format!("{ci}t{k}"),
                    format!("{} · {}", labels[ci], styles[k]),
                )
            })
            .collect()
    } else {
        labels
            .iter()
            .enumerate()
            .map(|(i, l)| (i.to_string(), l.clone()))
            .collect()
    };
    let entry_w = |(_, label): &(String, String)| 22.0 + 6.6 * label.chars().count() as f64;
    let legend_at: Vec<(f64, usize)> = {
        let mut out = Vec::with_capacity(entries.len());
        let (mut x, mut row) = (16.0, 0usize);
        for entry in &entries {
            let w = entry_w(entry);
            // Never wrap a row that has nothing on it yet: an entry wider than
            // the whole canvas overflows its own row, which is still readable
            // from the left, where starting off-screen is not readable at all.
            if x > 16.0 && x + w > width - 16.0 {
                row += 1;
                x = 16.0;
            }
            out.push((x, row));
            x += w;
        }
        out
    };
    let legend_rows = legend_at.last().map_or(1, |(_, row)| row + 1);
    // One row is 30.0 — exactly what this was before it could wrap, so a
    // one-row chart is unchanged down to the pixel.
    let legend_h = 14.0 + legend_rows as f64 * LEGEND_ROW_H;
    let height = head_h + legend_h + column_head_h + panel_h * rows as f64 + 10.0;
    // A grid's or an overlay's legend goes under its panels, where the eye
    // ends up after reading them; a stacked chart's sits above.
    let panels_top = if grouped { head_h } else { head_h + legend_h };
    let legend_top = if grouped {
        head_h + column_head_h + panel_h * rows as f64
    } else {
        head_h
    };

    let mut s = String::new();
    let _ = write!(
        s,
        r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width:.0} {height:.0}" width="{width:.0}" height="{height:.0}" font-family="ui-sans-serif, system-ui, -apple-system, Segoe UI, Helvetica, Arial, sans-serif">
<style>
  :root {{ color-scheme: light dark; }}
  .surface {{ fill: #fcfcfb; }}
  .ink {{ fill: #0b0b0b; }}
  .ink-2 {{ fill: #52514e; }}
  .grid {{ stroke: #dcdbd6; stroke-width: 1; }}
  .axis {{ stroke: #b4b3ac; stroke-width: 1; }}
"##
    );
    // Lines carry a series colour as `stroke` only. A CSS rule beats a
    // presentation attribute, so a class that also set `fill` would override
    // the `fill="none"` on every polyline and paint each curve as a filled
    // area under itself — which is exactly what it did. The dot fills are a
    // separate set of classes, emitted after, and only markers wear them.
    for (i, color) in SERIES_COLORS.iter().enumerate().take(labels.len()) {
        let _ = writeln!(s, "  .s{i} {{ stroke: {}; }}", color.0);
    }
    for (i, color) in SERIES_COLORS.iter().enumerate().take(labels.len()) {
        let _ = writeln!(s, "  .f{i} {{ fill: {}; }}", color.0);
    }
    for &(ci, k) in &shaded {
        let c = tint(SERIES_COLORS[ci].0, "#fcfcfb", SHADES[styles.len() - 1][k]);
        let _ = writeln!(
            s,
            "  .s{ci}t{k} {{ stroke: {c}; }}\n  .f{ci}t{k} {{ fill: {c}; }}"
        );
    }
    // Last, so the later rule wins and an overlapping marker keeps its
    // surface-coloured separating ring.
    let _ = writeln!(s, "  .mark-ring {{ stroke: #fcfcfb; stroke-width: 2; }}");
    // Dark mode is selected, not flipped: its own step of each hue against the
    // dark surface. Declared under both the OS media query and the explicit
    // theme attribute so a viewer's toggle wins in either direction.
    let mut dark = String::new();
    let _ = write!(
        dark,
        "    .surface {{ fill: #1a1a19; }}\n    .ink {{ fill: #ffffff; }}\n    .ink-2 {{ fill: #c3c2b7; }}\n    .grid {{ stroke: #35342f; }}\n    .axis {{ stroke: #56554e; }}\n"
    );
    for (i, color) in SERIES_COLORS.iter().enumerate().take(labels.len()) {
        let _ = writeln!(
            dark,
            "    .s{i} {{ stroke: {}; fill: {}; }}",
            color.1, color.1
        );
    }
    for &(ci, k) in &shaded {
        let c = tint(SERIES_COLORS[ci].1, "#1a1a19", SHADES[styles.len() - 1][k]);
        let _ = writeln!(
            dark,
            "    .s{ci}t{k} {{ stroke: {c}; }}\n    .f{ci}t{k} {{ fill: {c}; }}"
        );
    }
    let _ = writeln!(
        dark,
        "    .mark-ring {{ stroke: #1a1a19; stroke-width: 2; }}"
    );
    let _ = write!(
        s,
        "  @media (prefers-color-scheme: dark) {{\n{dark}  }}\n  :root[data-theme=\"dark\"] {{\n{dark}  }}\n</style>\n"
    );

    let _ = write!(
        s,
        r#"<rect class="surface" x="0" y="0" width="{width:.0}" height="{height:.0}"/>
<text class="ink" x="16" y="26" font-size="16" font-weight="600">orangu throughput vs context</text>
<text class="ink-2" x="16" y="44" font-size="11">{} · showing {} ({} of {} rows)</text>
"#,
        esc(subtitle),
        esc(newest_date),
        records.len(),
        all_records.len()
    );

    // Identity is never colour alone: every series is named here and each
    // line's right-hand end is direct-labelled in the chart below.
    for ((class, label), &(lx, row)) in entries.iter().zip(&legend_at) {
        let ly = legend_top + row as f64 * LEGEND_ROW_H;
        let _ = write!(
            s,
            r#"<circle class="f{class}" cx="{:.1}" cy="{:.1}" r="4"/><text class="ink" x="{:.1}" y="{:.1}" font-size="11">{}</text>"#,
            lx + 4.0,
            ly + 6.0,
            lx + 14.0,
            ly + 10.0,
            esc(label)
        );
        s.push('\n');
    }

    let top = panels_top;
    for (col, (title, panels)) in columns.iter().enumerate() {
        let ox = col as f64 * panel_w;
        if axes.grid {
            let _ = writeln!(
                s,
                r#"<text class="ink" x="{:.1}" y="{:.1}" font-size="14" font-weight="600">{}</text>"#,
                ox + PAD_L,
                top + 12.0,
                esc(title)
            );
        }
        for (row, chart) in panels.iter().enumerate() {
            render_chart(
                &mut s,
                chart,
                (ox, top + column_head_h + row as f64 * panel_h),
                (panel_w, panel_h),
                scale,
                &axes.y,
                shared,
            );
        }
    }

    s.push_str("</svg>\n");
    s
}

/// The context and rate range a panel's axes cover.
#[derive(Clone, Copy)]
struct Extent {
    x_max: f64,
    v_min: f64,
    v_max: f64,
}

impl Extent {
    fn of(points: impl Iterator<Item = (u32, f64)>) -> Extent {
        points.fold(
            Extent {
                x_max: 1.0,
                v_min: f64::INFINITY,
                v_max: 0.0,
            },
            |e, (n, v)| Extent {
                x_max: e.x_max.max(n as f64),
                v_min: e.v_min.min(v),
                v_max: e.v_max.max(v),
            },
        )
    }
}

/// Draw one `w` × `h` panel with its top-left corner at `(ox, oy)`. `shared`
/// is the extent every panel of a grid takes; `None` fits the panel's own.
fn render_chart(
    s: &mut String,
    chart: &Chart,
    (ox, oy): (f64, f64),
    (w, h): (f64, f64),
    scale: Option<(f64, f64)>,
    y_label: &str,
    shared: Option<Extent>,
) {
    let plot_w = w - PAD_L - PAD_R;
    let plot_h = h - PAD_T - PAD_B;
    let x0 = ox + PAD_L;
    let y0 = oy + PAD_T;

    let all: Vec<(u32, f64)> = chart
        .lines
        .iter()
        .flat_map(|l| l.points.iter().copied())
        .collect();
    let Extent {
        x_max,
        v_min,
        v_max,
    } = shared.unwrap_or_else(|| Extent::of(all.iter().copied()));
    // Decade-aligned bounds, so every gridline is a round number and the ratio
    // between two curves can be read off the axis.
    let (lo, hi) = match scale {
        Some((lo, hi)) => (axis_floor(lo.max(1e-6)), axis_ceil(hi.max(lo * 1.5))),
        None => {
            let lo = axis_floor(v_min.max(1e-6));
            (lo, axis_ceil(v_max.max(lo * 1.5)))
        }
    };

    // Context starts at 0 (a decode depth really is 0), so the x-axis is linear
    // from zero rather than from the smallest measured length.
    let px = |n: u32| -> f64 { x0 + plot_w * (n as f64 / x_max) };
    let py = |v: f64| -> f64 {
        let t = (v.max(1e-6).log10() - lo.log10()) / (hi.log10() - lo.log10());
        y0 + plot_h - plot_h * t.clamp(0.0, 1.0)
    };

    let _ = write!(
        s,
        r#"<text class="ink" x="{x0:.1}" y="{:.1}" font-size="13" font-weight="600">{}</text>"#,
        y0 - 14.0,
        esc(&chart.title)
    );
    s.push('\n');

    // Log gridlines at 1/2/5 × each decade.
    let mut decade = 10f64.powf(lo.log10().floor());
    while decade <= hi + 1e-9 {
        for m in [1.0, 2.0, 5.0] {
            let v = decade * m;
            if v < lo - 1e-9 || v > hi + 1e-9 {
                continue;
            }
            let y = py(v);
            let _ = write!(
                s,
                r#"<line class="grid" x1="{x0:.1}" y1="{y:.1}" x2="{:.1}" y2="{y:.1}"/><text class="ink-2" x="{:.1}" y="{:.1}" font-size="9" text-anchor="end">{}</text>"#,
                x0 + plot_w,
                x0 - 7.0,
                y + 3.0,
                fmt_num(v)
            );
            s.push('\n');
        }
        decade *= 10.0;
    }
    let _ = write!(
        s,
        r#"<line class="axis" x1="{x0:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}"/>"#,
        y0 + plot_h,
        x0 + plot_w,
        y0 + plot_h
    );
    s.push('\n');
    let _ = write!(
        s,
        r#"<text class="ink-2" x="{:.1}" y="{:.1}" font-size="10" transform="rotate(-90 {:.1} {:.1})" text-anchor="middle">{}</text>"#,
        x0 - 46.0,
        y0 + plot_h / 2.0,
        x0 - 46.0,
        y0 + plot_h / 2.0,
        esc(y_label)
    );
    s.push('\n');

    // X ticks at the context lengths actually measured — they are the only
    // places the curves carry information.
    let mut xs: Vec<u32> = all.iter().map(|(n, _)| *n).collect();
    xs.sort_unstable();
    xs.dedup();
    let mut last_x = f64::NEG_INFINITY;
    for n in xs {
        let x = px(n);
        if x - last_x < 34.0 {
            continue;
        }
        last_x = x;
        let _ = write!(
            s,
            r#"<line class="grid" x1="{x:.1}" y1="{:.1}" x2="{x:.1}" y2="{:.1}"/><text class="ink-2" x="{x:.1}" y="{:.1}" font-size="9" text-anchor="middle">{n}</text>"#,
            y0,
            y0 + plot_h,
            y0 + plot_h + 15.0
        );
        s.push('\n');
    }
    let _ = write!(
        s,
        r#"<text class="ink-2" x="{:.1}" y="{:.1}" font-size="10" text-anchor="middle">{}</text>"#,
        x0 + plot_w / 2.0,
        y0 + plot_h + 34.0,
        esc(&chart.x_title)
    );
    s.push('\n');

    // Two passes: every line, then every dot. Interleaving them lets one
    // series' line paint over another's markers, which is what made curves
    // this close together read as one smeared band. Lines are the mark that
    // carries the shape; the dots only say where a measurement actually
    // exists, so they belong on top of all of it.
    let order: Vec<&Line> = chart.lines.iter().collect();

    for line in &order {
        if line.points.len() < 2 {
            continue;
        }
        let d: Vec<String> = line
            .points
            .iter()
            .map(|(n, v)| format!("{:.1},{:.1}", px(*n), py(*v)))
            .collect();
        let _ = write!(
            s,
            r#"<polyline class="s{}" fill="none" stroke-width="2" stroke-linejoin="round" stroke-linecap="round" points="{}"/>"#,
            line.class(),
            d.join(" ")
        );
        s.push('\n');
    }

    for line in &order {
        let ci = line.class();
        for (n, v) in &line.points {
            let _ = write!(
                s,
                r#"<circle class="f{ci} mark-ring" cx="{:.1}" cy="{:.1}" r="4"><title>{} · {} · n={n} · {v:.2}</title></circle>"#,
                px(*n),
                py(*v),
                esc(&line.label),
                esc(&line.date)
            );
            s.push('\n');
        }
    }

    // Direct-label each line's right-hand end, in the line's colour — the
    // number a reader wants without matching a colour to the legend. Nudged
    // vertically off any label already placed, since two engines can end
    // close together.
    // Highest end first, so a nudged label moves down and keeps the lines'
    // order.
    let mut by_end = order.clone();
    by_end.sort_by(|a, b| {
        let end = |l: &Line| l.points.last().map_or(0.0, |p| p.1);
        end(b).total_cmp(&end(a))
    });
    // Only labels that start at the same x can collide.
    let mut placed: Vec<(f64, f64)> = Vec::new();
    for line in &by_end {
        if let Some((n, v)) = line.points.last() {
            let x = px(*n) + 9.0;
            let mut y = py(*v) + 3.5;
            while placed
                .iter()
                .any(|(ox, oy)| (ox - x).abs() < 1.0 && (oy - y).abs() < 11.0)
            {
                y += 11.0;
            }
            placed.push((x, y));
            let _ = write!(
                s,
                r#"<text class="f{}" x="{x:.1}" y="{y:.1}" font-size="10" font-weight="600">{}</text>"#,
                line.class(),
                fmt_num(*v)
            );
            s.push('\n');
        }
    }
}

/// `#rrggbb` `color` mixed a fraction `t` of the way towards `surface`.
fn tint(color: &str, surface: &str, t: f64) -> String {
    let rgb = |hex: &str| -> [f64; 3] {
        std::array::from_fn(|i| {
            u8::from_str_radix(hex.get(1 + 2 * i..3 + 2 * i).unwrap_or("00"), 16).unwrap_or(0)
                as f64
        })
    };
    let (c, b) = (rgb(color), rgb(surface));
    let mix = |i: usize| (c[i] + (b[i] - c[i]) * t).round() as u8;
    format!("#{:02x}{:02x}{:02x}", mix(0), mix(1), mix(2))
}

/// Largest `1/2/5 × 10^k` at or below `v` — a whole decade of headroom below
/// the slowest measurement would leave every curve squashed into the top third.
fn axis_floor(v: f64) -> f64 {
    let d = 10f64.powf(v.log10().floor());
    for m in [5.0, 2.0] {
        if v >= d * m {
            return d * m;
        }
    }
    d
}

/// Smallest `1/2/5 × 10^k` at or above `v`.
fn axis_ceil(v: f64) -> f64 {
    let d = 10f64.powf(v.log10().floor());
    for m in [1.0, 2.0, 5.0] {
        if v <= d * m {
            return d * m;
        }
    }
    d * 10.0
}

/// Axis and direct-label numbers: whole once the value is big enough for a
/// decimal to be noise, one decimal below that so a log axis's low end does not
/// print `2 2 5` for 2.0/2.5/5.0.
fn fmt_num(v: f64) -> String {
    if v >= 10.0 {
        format!("{v:.0}")
    } else {
        format!("{v:.1}")
    }
}

/// XML-escape text destined for a text node or an attribute value.
fn esc(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A mode the chart does not know about is silently dropped — every row is
    /// filtered by `r.mode == mode`, so an unrecognised one renders a header and
    /// an empty page. That is exactly what happened when `--decode-cpu` first
    /// wrote `mode: "cpu"` rows: a chart with a legend and no plot.
    #[test]
    fn the_cpu_mode_is_plotted_rather_than_filtered_away() {
        let recs = [
            rec("2026-07-29", "decode CPU", "cpu", 0, 14.4),
            rec("2026-07-29", "decode CPU", "cpu", 1024, 15.7),
        ];
        let svg = render_labelled(&recs, "test", None, Labels::default());
        assert!(
            svg.contains("CPU per generated token"),
            "the cpu panel is missing from the SVG"
        );
        // Two points means a path with a line in it, not just axes.
        assert!(
            svg.matches("<circle").count() >= 2,
            "expected a marker per point, got {}",
            svg.matches("<circle").count()
        );
    }

    /// The same trap, for the three modes `super::moe` writes. Registering a
    /// mode in the panel list is a separate edit from emitting its rows, and
    /// forgetting it costs nothing at write time and everything at read time
    /// — the rows land in the history file and simply never appear.
    #[test]
    fn every_moe_mode_is_plotted_rather_than_filtered_away() {
        for (mode, expected) in [
            ("moe_union", "expert weight re-reads"),
            ("moe_mb", "dequantized per token"),
            ("moe_majflt", "major faults"),
            ("moe_hit", "resident when asked"),
            // Written by `moe::io_records` for every model, not just MoE
            // ones. Added here in the same edit that registered them above,
            // which is the discipline this test exists to enforce — the
            // first version of that edit wrote the rows and forgot the
            // panel, and the chart cheerfully reported "3 of 3 rows" while
            // drawing one.
            ("io_mb_per_token", "MiB read from disk per token"),
            ("io_majflt", "major faults per repetition (all models)"),
            ("storage_mb_s", "read throughput against request size"),
            ("download_mb_s", "throughput against connections"),
        ] {
            let recs = [
                rec("2026-08-08", "orangu", mode, 128, 1.4),
                rec("2026-08-08", "orangu", mode, 512, 3.2),
            ];
            let svg = render_labelled(&recs, "test", None, Labels::default());
            assert!(svg.contains(expected), "the {mode} panel is missing");
            assert!(
                svg.matches("<circle").count() >= 2,
                "{mode}: expected a marker per point, got {}",
                svg.matches("<circle").count()
            );
        }
    }

    /// A fully cached model reads nothing from disk, and then the storage
    /// panels are two plots of zero under the throughput ones. They are
    /// left out — and drawn again the moment a row records a byte read.
    #[test]
    fn storage_panels_are_left_out_when_nothing_was_read_from_disk() {
        let cached = [
            rec("2026-09-17", "orangu", "tg", 0, 70.0),
            rec("2026-09-17", "orangu", "io_mb_per_token", 0, 0.0),
            rec("2026-09-17", "orangu", "io_majflt", 0, 12.0),
        ];
        let svg = render_labelled(&cached, "test", None, Labels::default());
        assert!(svg.contains("Decode"), "{svg}");
        assert!(
            !svg.contains("MiB read from disk"),
            "a zero panel was drawn"
        );
        assert!(
            !svg.contains("major faults per repetition"),
            "a zero panel was drawn"
        );

        let streamed = [
            rec("2026-09-17", "orangu", "tg", 0, 7.0),
            rec("2026-09-17", "orangu", "io_mb_per_token", 0, 640.0),
            rec("2026-09-17", "orangu", "io_majflt", 0, 12000.0),
        ];
        let svg = render_labelled(&streamed, "test", None, Labels::default());
        assert!(svg.contains("MiB read from disk"), "{svg}");
        assert!(svg.contains("major faults per repetition"), "{svg}");
    }

    /// `--chart-grid` draws a panel per label group and mode, each a line per
    /// series, with the two series coloured the same in every panel.
    #[test]
    fn a_grid_draws_one_panel_per_group_and_mode() {
        let mut recs = Vec::new();
        for model in ["model-a", "model-b", "model-c"] {
            for arm in ["ARM=old", "ARM=new"] {
                for (mode, n) in [("pp", 512), ("pp", 2048), ("tg", 0), ("tg", 4096)] {
                    recs.push(rec(
                        "2026-10-26",
                        &format!("{model} · {arm}"),
                        mode,
                        n,
                        50.0,
                    ));
                }
            }
        }
        let svg = render_labelled(
            &recs,
            "test",
            None,
            Labels {
                grid: true,
                ..Labels::default()
            },
        );
        for model in ["model-a", "model-b", "model-c"] {
            assert_eq!(svg.matches(&format!(">{model}<")).count(), 2, "{model}");
        }
        assert!(svg.contains(">Prefill — prompt processing<"), "{svg}");
        assert!(svg.contains(">Decode — token generation<"), "{svg}");
        // Six panels of two lines; the legend names each series once.
        assert_eq!(svg.matches("<polyline").count(), 12);
        assert_eq!(svg.matches(">ARM=old<").count(), 1);
        assert!(svg.contains(r#"width="960""#), "two columns wide");

        // A model measured on two devices keeps its series' colours and
        // names the device in its panels' titles; one measured on one device
        // keeps its plain name.
        let mut split = recs.clone();
        for r in &mut split {
            r.device = Some("card".into());
        }
        let other: Vec<Record> = split
            .iter()
            .filter(|r| r.label.starts_with("model-c"))
            .map(|r| Record {
                device: Some("card (split 2)".into()),
                ..r.clone()
            })
            .collect();
        split.extend(other);
        let svg = render_labelled(
            &split,
            "t",
            None,
            Labels {
                grid: true,
                ..Labels::default()
            },
        );
        assert_eq!(
            svg.matches(">ARM=old<").count(),
            1,
            "one legend entry per series"
        );
        assert!(svg.contains(">model-c · card (split 2)<"), "{svg}");
        assert!(svg.contains(">model-c · card<"), "{svg}");
        assert!(svg.contains(">model-a<"), "{svg}");
    }

    /// `--chart-overlay` draws every group and mode on one panel: a hue per
    /// group, a lighter shade of it for the earlier series, one legend entry
    /// per line, no dashes.
    #[test]
    fn an_overlay_draws_every_line_on_one_panel_in_shades() {
        let mut recs = Vec::new();
        for model in ["prompt-a", "prompt-b"] {
            for arm in ["ARM=old", "ARM=new"] {
                for (n, v) in [(512, 900.0), (2048, 800.0)] {
                    recs.push(rec("2026-10-26", &format!("{model} · {arm}"), "pp", n, v));
                }
            }
        }
        for arm in ["ARM=old", "ARM=new"] {
            for (n, v) in [(0, 6.0), (4096, 5.0)] {
                recs.push(rec("2026-10-26", &format!("decode-a · {arm}"), "tg", n, v));
            }
        }
        let svg = render_labelled(
            &recs,
            "t",
            None,
            Labels {
                overlay: true,
                ..Labels::default()
            },
        );
        assert_eq!(svg.matches("<polyline").count(), 6, "one panel, every line");
        assert_eq!(
            svg.matches(">Prefill — prompt processing · Decode — token generation<")
                .count(),
            1
        );
        assert!(!svg.contains("dasharray"), "{svg}");
        assert!(
            svg.contains(">decode-a · ARM=old<") && svg.contains(">prompt-b · ARM=new<"),
            "{svg}"
        );
        // The newer series is the hue itself, the older a lighter shade of it.
        assert!(
            svg.contains(&format!(".s0t1 {{ stroke: {}; }}", SERIES_COLORS[0].0)),
            "{svg}"
        );
        let older = tint(SERIES_COLORS[0].0, "#fcfcfb", 0.5);
        assert!(
            svg.contains(&format!(".s0t0 {{ stroke: {older}; }}")),
            "{svg}"
        );
        assert_ne!(older, SERIES_COLORS[0].0);
    }

    /// Every panel of a grid takes the same axes: model-c's 5 tok/s and the
    /// others' 500 share one log range, and a prefill at 2048 sits halfway
    /// along the decode panels' 4096.
    #[test]
    fn a_grid_shares_its_axes_and_puts_the_legend_below() {
        let mut recs = Vec::new();
        for (model, v) in [("model-a", 500.0), ("model-c", 5.0)] {
            for (mode, n) in [("pp", 512), ("pp", 2048), ("tg", 0), ("tg", 4096)] {
                recs.push(rec("2026-10-26", &format!("{model} · ARM=new"), mode, n, v));
            }
        }
        let svg = render_labelled(
            &recs,
            "t",
            None,
            Labels {
                grid: true,
                ..Labels::default()
            },
        );
        assert_eq!(svg.matches(r#"text-anchor="end">2.0<"#).count(), 4, "{svg}");
        assert_eq!(svg.matches(r#"text-anchor="end">500<"#).count(), 4, "{svg}");
        let half = PAD_L + (GRID_PANEL_W - PAD_L - PAD_R) / 2.0;
        assert!(svg.contains(&format!(r#"cx="{half:.1}""#)), "{svg}");
        // The legend's swatch sits below the last panel.
        let swatch = svg.find(r#"<circle class="f0" cx="#).unwrap();
        let cy: f64 = svg[swatch..].split('"').nth(5).unwrap().parse().unwrap();
        assert!(cy > PANEL_H * 2.0, "legend at y={cy}");
    }

    /// `--chart-panels pp,tg` keeps exactly those panels, whatever else the
    /// file holds; empty keeps everything, which is what every chart drawn
    /// before the option existed did.
    #[test]
    fn chart_panels_select_which_modes_are_drawn() {
        let recs = [
            rec("2026-09-17", "orangu", "tg", 0, 70.0),
            rec("2026-09-17", "orangu", "pp", 512, 500.0),
            rec("2026-09-17", "orangu", "moe_mb", 512, 2.0),
        ];
        let only = render_labelled(
            &recs,
            "test",
            None,
            Labels {
                panels: vec!["pp".to_string(), "tg".to_string()],
                ..Labels::default()
            },
        );
        assert!(
            only.contains("Prefill") && only.contains("Decode"),
            "{only}"
        );
        assert!(!only.contains("dequantized per token"), "{only}");
        let all = render_labelled(&recs, "test", None, Labels::default());
        assert!(all.contains("dequantized per token"), "{all}");
    }

    fn rec(date: &str, label: &str, mode: &str, n: u32, best: f64) -> Record {
        Record {
            date: date.into(),
            label: label.into(),
            mode: mode.into(),
            n,
            best,
            mean: best,
            sd: 0.0,
            sd_sample: None,
            device: None,
        }
    }

    /// A record that names the device it was measured on.
    fn rec_on(date: &str, label: &str, device: &str, mode: &str, n: u32, best: f64) -> Record {
        Record {
            device: Some(device.into()),
            ..rec(date, label, mode, n, best)
        }
    }

    #[test]
    fn a_pinned_axis_puts_the_same_rate_at_the_same_height_in_two_charts() {
        // The reason `--chart-scale` exists: a "before" chart and an "after"
        // chart fitted independently each fill their own frame, so two very
        // different sets of numbers draw almost the same picture. Pinned, a
        // point's height means the same rate in both.
        let before = [rec("2026-07-25", "orangu", "pp", 158, 90.0)];
        let after = [rec("2026-07-25", "orangu", "pp", 158, 450.0)];
        let scale = Some((50.0, 500.0));

        // The *last* circle, not the first: the legend swatch is a circle too,
        // and it sits at a fixed height in the header regardless of the data.
        let y = |svg: &str| -> f64 {
            let at = svg.rfind("<circle").expect("a data point");
            let cy = svg[at..].find("cy=\"").expect("cy") + at + 4;
            svg[cy..].split('"').next().unwrap().parse().unwrap()
        };
        let pinned = y(&render_labelled(&before, "t", scale, Labels::default()))
            - y(&render_labelled(&after, "t", scale, Labels::default()));
        assert!(
            pinned > 20.0,
            "pinned: the 5× faster run must sit visibly higher, got {pinned}px"
        );

        // Unpinned, each chart's axis re-fits to its own decade, so a 5×
        // difference all but disappears — the two points land within a few
        // pixels of each other. That is the failure mode, quantified.
        let fitted = (y(&render_labelled(&before, "t", None, Labels::default()))
            - y(&render_labelled(&after, "t", None, Labels::default())))
        .abs();
        assert!(
            fitted < pinned / 10.0,
            "unpinned should collapse the difference (got {fitted}px against \
             {pinned}px pinned) — that collapse is what --chart-scale exists to stop"
        );
    }

    #[test]
    fn there_are_exactly_two_charts_prefill_and_decode() {
        let svg = render_labelled(
            &[
                rec("2026-07-25", "orangu", "pp", 158, 89.0),
                rec("2026-07-25", "orangu", "pp", 1120, 112.0),
                rec("2026-07-25", "orangu", "tg", 0, 43.0),
                rec("2026-07-25", "orangu", "tg", 1024, 29.0),
            ],
            "test",
            None,
            Labels::default(),
        );
        assert!(svg.starts_with("<svg") && svg.ends_with("</svg>\n"));
        assert_eq!(svg.matches("Prefill — prompt processing").count(), 1);
        assert_eq!(svg.matches("Decode — token generation").count(), 1);
        assert!(svg.contains("prompt length (tokens)"));
        assert!(svg.contains("context length (tokens)"));
    }

    #[test]
    fn a_series_across_contexts_is_one_line_not_scattered_points() {
        let svg = render_labelled(
            &[
                rec("2026-07-25", "orangu", "pp", 158, 89.0),
                rec("2026-07-25", "orangu", "pp", 574, 114.0),
                rec("2026-07-25", "orangu", "pp", 1120, 112.0),
            ],
            "t",
            None,
            Labels::default(),
        );
        // One polyline through all three contexts.
        assert_eq!(svg.matches("<polyline").count(), 1);
        assert_eq!(svg.matches("<circle").count(), 3 + 1); // + the legend swatch
    }

    #[test]
    fn each_engine_gets_its_own_line_in_its_own_colour() {
        let svg = render_labelled(
            &[
                rec("2026-07-25", "orangu", "pp", 158, 89.0),
                rec("2026-07-25", "orangu", "pp", 1120, 112.0),
                rec("2026-07-25", "reference", "pp", 158, 818.0),
                rec("2026-07-25", "reference", "pp", 1120, 1062.0),
            ],
            "t",
            None,
            Labels::default(),
        );
        assert_eq!(svg.matches("<polyline").count(), 2);
        assert!(svg.contains("#2a78d6") && svg.contains("#eb6834"));
        // Lines must not be filled: a class that set `fill` would beat the
        // `fill="none"` attribute and paint each curve as a filled area.
        assert!(!svg.contains(".s0 { stroke: #2a78d6; fill:"));
        assert!(svg.contains(".s0 { stroke: #2a78d6; }"));
        assert!(svg.contains(".f0 { fill: #2a78d6; }"));
        for poly in svg.split("<polyline").skip(1) {
            let tag = &poly[..poly.find("/>").unwrap()];
            assert!(
                tag.contains(r#"fill="none""#),
                "unfilled line expected: {tag}"
            );
            assert!(!tag.contains(".f"), "a line must not wear a fill class");
        }
        assert!(svg.contains(">orangu<") && svg.contains(">reference<"));
    }

    /// Two cards, one model, one label — the shape `--device` made possible
    /// and the shape this chart used to draw as a single series with two
    /// points at every x. Two lines, and each device named in the legend.
    #[test]
    fn one_label_on_two_devices_draws_two_lines() {
        let svg = render_labelled(
            &[
                rec_on("2026-08-10", "model-a", "api/first card", "tg", 0, 43.0),
                rec_on("2026-08-10", "model-a", "api/first card", "tg", 512, 41.0),
                rec_on("2026-08-10", "model-a", "api/second card", "tg", 0, 21.0),
                rec_on("2026-08-10", "model-a", "api/second card", "tg", 512, 20.0),
            ],
            "t",
            None,
            Labels::default(),
        );
        assert_eq!(svg.matches("<polyline").count(), 2, "{svg}");
        assert!(
            svg.contains("first card") && svg.contains("second card"),
            "{svg}"
        );
        // Both rates survive: the two series are not reduced against each
        // other the way two rows of one series at the same x would be. (The
        // direct label at a line's end is its last point, so 41 and 20.)
        assert!(svg.contains(">41<") && svg.contains(">20<"), "{svg}");
        assert!(
            svg.contains("n=0 · 43.00") && svg.contains("n=0 · 21.00"),
            "{svg}"
        );
    }

    /// The same records with one device between them must draw exactly what
    /// they drew before the column existed — one line, and a legend that says
    /// `model-a`, not `model-a · api/first card`.
    #[test]
    fn one_device_changes_nothing_about_the_chart() {
        let points = |device: Option<&str>| {
            [(0, 43.0), (512, 41.0)].map(|(n, best)| Record {
                device: device.map(str::to_string),
                ..rec("2026-08-10", "model-a", "tg", n, best)
            })
        };
        let bare = render_labelled(&points(None), "t", None, Labels::default());
        let named = render_labelled(
            &points(Some("api/first card")),
            "t",
            None,
            Labels::default(),
        );
        assert_eq!(bare, named);
        assert!(bare.contains(">model-a<") && !bare.contains("first card"));
    }

    /// Series names got long the moment a row could carry a device and a
    /// `--label` prefix, and the legend laid them out on one row by
    /// accumulating x — so a four-series comparison put three of its four
    /// names past the right edge of the canvas, on the chart drawn to compare
    /// them. Every entry has to start inside the canvas.
    #[test]
    fn a_legend_too_wide_for_one_row_wraps_instead_of_running_off_the_edge() {
        let long = |n: u32| {
            format!("a-fairly-long-model-name-Q4_K_M · VAR=value{n} · api/some graphics card")
        };
        let records: Vec<Record> = (0..4)
            .flat_map(|series| {
                [(0, 40.0), (512, 38.0)]
                    .map(|(n, best)| rec("2026-08-10", &long(series), "tg", n, best))
            })
            .collect();
        let svg = render_labelled(&records, "t", None, Labels::default());
        assert_eq!(svg.matches("<polyline").count(), 4, "four series expected");
        // Every legend entry starts on the canvas. (The `viewBox` is fixed at
        // WIDTH; an entry placed past it is drawn nowhere a reader can see.)
        let mut entries = 0;
        for caps in svg.split("<text class=\"ink\" x=\"").skip(1) {
            let Some((x, rest)) = caps.split_once('"') else {
                continue;
            };
            // This element's own text, not the rest of the document — the
            // first version of this loop asked whether *anything after* the
            // x attribute mentioned the series, which every element does.
            let Some((body, _)) = rest.split_once("</text>") else {
                continue;
            };
            if !body.contains("VAR=value") {
                continue;
            }
            entries += 1;
            let x: f64 = x.parse().expect("a numeric x");
            assert!(
                x < WIDTH,
                "legend entry at x={x} is off a {WIDTH}-wide canvas"
            );
        }
        assert_eq!(entries, 4, "every series must be named in the legend");
        // And the extra rows are paid for in height rather than drawn over the
        // first chart panel.
        assert!(svg.contains("height=\"474\""), "{}", &svg[..200]);
    }

    /// The file accumulates every run; the chart is only ever the newest date
    /// in it. A superseded run must leave no line, no marker and no direct
    /// label — otherwise the chart is read as a comparison between two builds
    /// when one of them no longer exists.
    #[test]
    fn only_the_newest_date_is_drawn() {
        let svg = render_labelled(
            &[
                rec("2026-07-25", "orangu", "pp", 158, 60.0),
                rec("2026-07-25", "orangu", "pp", 1120, 80.0),
                rec("2026-07-25", "orangu pre-P1", "pp", 158, 40.0),
                rec("2026-07-25", "orangu pre-P1", "pp", 1120, 50.0),
                rec("2026-08-01", "orangu", "pp", 158, 89.0),
                rec("2026-08-01", "orangu", "pp", 1120, 112.0),
            ],
            "t",
            None,
            Labels::default(),
        );
        // One series, one line — not three.
        assert_eq!(svg.matches("<polyline").count(), 1);
        assert_eq!(svg.matches(">112<").count(), 1);
        assert_eq!(svg.matches(">80<").count(), 0);
        // A label that only appears on the superseded date is gone entirely,
        // legend included.
        assert!(!svg.contains("pre-P1"));
        assert_eq!(svg.matches(">orangu<").count(), 1);
        // No fading left over from when history was overlaid.
        assert!(!svg.contains("stroke-opacity"));
    }

    #[test]
    fn the_log_axis_covers_both_engines_with_round_gridlines() {
        let svg = render_labelled(
            &[
                rec("2026-07-25", "orangu", "pp", 1120, 112.0),
                rec("2026-07-25", "reference", "pp", 1120, 1062.0),
            ],
            "t",
            None,
            Labels::default(),
        );
        assert!(svg.contains("tok/s (log)"));
        // 1/2/5 bounds hugging 112..1062, not a whole decade either side.
        assert_eq!(axis_floor(112.0), 100.0);
        assert_eq!(axis_ceil(1062.0), 2000.0);
        assert_eq!(axis_floor(25.63), 20.0);
        assert_eq!(axis_ceil(43.0), 50.0);
        assert!(svg.contains(">100<") && svg.contains(">1000<"));
    }

    #[test]
    fn markup_from_a_label_is_escaped_not_emitted() {
        let svg = render_labelled(
            &[rec("2026-07-25", "a<b>&\"c", "pp", 8, 1.0)],
            "t",
            None,
            Labels::default(),
        );
        assert!(!svg.contains("a<b>"));
        assert!(svg.contains("a&lt;b&gt;&amp;&quot;c"));
    }

    #[test]
    fn labels_past_the_last_colour_slot_are_dropped_not_recoloured() {
        let mut recs = Vec::new();
        for i in 0..SERIES_COLORS.len() + 2 {
            recs.push(rec("2026-07-25", &format!("build{i}"), "pp", 1024, 10.0));
        }
        let svg = render_labelled(&recs, "t", None, Labels::default());
        assert!(!svg.contains(&format!(">build{}<", SERIES_COLORS.len() + 1)));
        assert!(svg.contains(">build0<"));
    }
}
