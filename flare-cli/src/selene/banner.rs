/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Static terminal startup banner for `flare selene`: hand-crafted `selene` wordmark above a wide
//! cratered lunar panorama, with a star rising behind the lunar horizon and unleashing a colossal
//! braided hyperflare arch across the sky.

use std::fmt::Write as _;

pub(super) const WIDTH: usize = 80;
pub(super) const ROWS: usize = 16;

const ART: [&str; ROWS] = [
    "      ·                    ✧           ·           ⠈⢀⣠⣦⣠⣶⣤⣶⣦⣄⣴⣾⣦⣤⣴⣤⣄⣀⡄⠠     ·   ",
    "   ✦        ██╗       ·            •       · ⡀  ⣀⣠⣴⣒⣯⣿⣿⣿⢟⣟⣿⣿⠿⠿⠟⠛⠉⣿⠻⠻⢻⣿⣿⣶⣦⣤⣈     ",
    "            ██║                      ✧        ⣠⢞⣯⣾⠿⠛⣙⣻⣿⠿⠟⠁ ⠁     ⠁   ⠈⠛⡫⠝⢿⣿⣷⣦   ",
    " ████╗ ████╗██║ ████╗ ████╗ ████╗  ·        ⣠⢿⣿⡿⠋⡈⣠⣶⠟⠟⠙       ·          ⠌⣿⣏⣿⣧⠑ ",
    " ██▄▄╗██▄██╗██║██▄██╗██╔██╗██▄██╗           ⣿⣼⡿⠁⢠⡾⠛⠋⠁    ·               ⢀⣿⣿⣿⡟  ",
    " ╚═██║██╔══╝██║██╔══╝██║██║██╔══╝          ⠐⢿⣾⣇ ⣿⠁                  ⡀  ⢀⣡⣾⢟⣿⠟⠁  ",
    " ████║╚████╗██║╚████╗██║██║╚████╗   ✧        ⠹⣿⣦⣧⣤⣦⣤⣤⣀       ⠠⣀⣀⣀⣤⣤⣤⣄⣰⣾⣿⠿⠟⠉     ",
    " ╚═══╝ ╚═══╝╚═╝ ╚═══╝╚═╝╚═╝ ╚═══╝        ·  ⣠⣾⣿⣿⣿⣿⣿⣿⣿⣿⣿⣦⡀⣀⣠⡴⠖⣻⣭⣭⣶⣶⡿⠿⠛⠛⠉⡇        ",
    "                                          ⢀⣾⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣛⣛⣛⣉⣩⣤⣀⣀⣥⣤⠴⠃    ✦   ",
    "          ⢀⣀⣀⣀⣠⣤⣤⣤⣤⣴⣶⣶⣶⣶⣶⣶⣶⣾⣿⢿⣿⣿⡻⡟⣿⣿⣟⣟⣿⣟⣿⣿⣿⢿⣻⢿⢿⣿⣿⣿⣿⡿⣿⣿⣿⣿⣿⢿⣿⡶⡶⢶⢶⣶⣶⣶⣶⣤⣤⣤⣤⣤⣀⣀⣀⣀    ",
    "⣀⣀⣤⣤⡴⣶⣶⣿⣿⣿⣿⣿⣿⣿⣽⣿⢿⢽⢽⢽⢽⢽⢽⢽⢽⢽⢝⢽⢝⢽⢝⢽⢝⢽⢝⢽⢝⢽⢝⢽⢝⢽⢝⢽⢝⢽⢝⢽⢝⢽⢝⢽⢝⢽⢽⢽⢽⢽⢿⢽⢿⢿⢿⢶⢿⣾⣿⣿⣿⣯⣽⣯⣿⣙⣿⣻⡿⣿⢿⣷",
    "⢶⢶⢾⢿⢿⢽⢝⢽⢝⢽⢽⢽⢝⢽⢽⣽⣽⣽⣽⣽⣽⣽⣽⣽⢝⢽⢝⢽⢝⢽⢝⢽⢝⢽⢝⢽⢝⢵⢝⢵⢝⢽⢝⢽⣝⣽⣽⣽⣽⣽⣽⣽⣽⣽⣝⢽⢝⢽⢝⢽⢽⢽⣽⢽⢽⢽⢽⢽⣝⢽⢝⢽⢽⢽⢽⢝⢽⢽⢽⢽",
    "⢝⢽⢽⢽⣿⢿⢝⠝⠙⢽⣽⣿⣿⣿⣿⣿⢿⢿⠟⠽⠝⠽⢝⢽⢟⢿⢿⢿⣿⣽⣝⢽⢝⢽⢝⢵⢝⢵⢝⢵⢽⢿⣿⣽⣿⢿⢟⢿⢝⠑⠙⠑⠙⠝⢝⢽⢿⣿⣝⢽⢝⢿⢽⢽⢅⢄⢝⢵⢽⢿⢝⢽⢝⢽⢝⢽⢝⢽⢽⢽",
    "⢝⢽⢽⢽⢽⢽⢽⢽⢿⢽⣿⣿⣿⢿⢝⢽⢝⢽⡅⠄⠁ ⠁ ⠉⠑⢝⢵⢝⣿⣿⣿⢝⢽⢝⢽⢝⢵⢝⢽⢽⢽⢿⢿⣿⣵⣝⣽⢝⢀⢁⢀⢁⢄⢕⢵⣽⣿⢟⢽⢝⢵⢝⢵⢝⣵⣝⣽⣽⣽⣽⣽⣝⣽⣝⢽⢝⢽⢝⢽",
    "⢽⢽⢝⢽⢽⢽⢝⢽⢽⢽⢽⢿⢿⣿⣿⣽⣽⣽⣅⢄⢁⢄⢁⢄⢕⢴⢝⣵⣽⢿⢟⢽⢝⣽⣝⣽⣝⣽⣝⢽⢝⢽⢝⢽⢝⢽⢝⢽⢽⢵⢝⢵⢝⢽⢝⢽⢝⢽⢝⢵⢽⢽⣿⣽⣿⢿⢿⢿⢟⠕⠙⠝⠙⠽⢝⢿⢿⣿⣽⢽",
    "⢽⢽⢽⢽⢝⢽⢝⢽⢝⢽⢝⢽⢝⢽⢽⢽⢽⢽⢽⢵⢽⢵⢽⢽⢿⢽⢝⢽⢝⢽⢽⣽⣿⢿⢝⠅⠉⠑⠙⢽⢿⣿⢝⢽⢝⢽⢝⢽⢝⢽⢝⢽⢝⢽⢝⢽⢝⢽⢝⢽⢽⢽⢿⣿⣿⣽⢽⢽⢟⠄⠁⠄⢁⢄⢝⢵⢝⣽⢿⢽",
];

const STYLES: [&str; ROWS] = [
    "      s                    s           a           42224455556555555333     s   ",
    "   S        WWL       b            S       s 2  235666666665555445555555443     ",
    "            WWL                      s        456677654443 3     3   44566544   ",
    " WWWWL WWWWLWWL WWWWL WWWWL WWWWL  a        45777466653       s          565532 ",
    " WWWWLWWWWWLWWLWWWWWLWWLWWLWWWWWL           588776643    a               56554  ",
    " LLWWLWWLLLLWWLWWLLLLWWLWWLWWLLLL          2578 76                  5  6666544  ",
    " WWWWLLWWWWLWWLLWWWWLWWLWWLLWWWWL   s        688877777       33444436776665     ",
    " LLLLL LLLLLLLL LLLLLLLLLLL LLLLL        a  7788866667777666566787777643        ",
    "                                          777666666666678888886774555443    S   ",
    "          cccccccccccccccccccccccccccccccffffffffffffffffffccccccccccccccccc    ",
    "cccccccccccbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbcbbbbbbbbbbbbbbbbbbbbbcccc",
    "ccccccbbbbbbbbbbbbcbbbbbbbbbbbbbbbbbbaaabbbbbbcccccccbbbbbbbbcccbbbbcbbbbbbbbbbb",
    "bbbccccbcbcddddddddbdbbbddccdbbbbbbbaaaabbccccccbaaaaaaccccbccbbabaacbbbbbbbbcbb",
    "bbbccccccccddcbbbbcaz z zaaacddbbbbbbbbbbbccccbbbzzzaaaaaccbaaaabbbbcccbbbbbbbbb",
    "bbbbbbbccccddddcccbaaaaaaaaccccbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbccccccccabbbbbccdcb",
    "bbbbbbbbbbbbccbccccbbbbbcccbbbccccbdaabbccbbbbbbbbbbbbbbbbbbcccdcbbbczaaababbddc",
];

#[derive(Clone, Copy, PartialEq, Eq)]
struct Style {
    fg: Option<(u8, u8, u8)>,
    bold: bool,
}

fn palette(key: u8) -> Style {
    match key {
        // Wordmark: cool moonlight white with silver-slate 3D wireframe shadow.
        b'W' => Style {
            fg: Some((238, 244, 254)),
            bold: true,
        },
        b'L' => Style {
            fg: Some((134, 154, 186)),
            bold: false,
        },
        // Starfield glints.
        b'S' => Style {
            fg: Some((255, 232, 148)),
            bold: true,
        },
        b's' => Style {
            fg: Some((198, 212, 234)),
            bold: false,
        },
        // Lunar panorama: deep shadowed craters -> dark maria -> regolith -> bright ridges.
        b'z' => Style {
            fg: Some((46, 54, 68)),
            bold: false,
        },
        b'a' => Style {
            fg: Some((86, 98, 118)),
            bold: false,
        },
        b'b' => Style {
            fg: Some((132, 146, 168)),
            bold: false,
        },
        b'c' => Style {
            fg: Some((178, 190, 210)),
            bold: false,
        },
        b'd' => Style {
            fg: Some((222, 232, 246)),
            bold: true,
        },
        // Subtle warm-silver horizon rim-lighting cast by the rising star.
        b'f' => Style {
            fg: Some((204, 198, 192)),
            bold: false,
        },
        b'g' => Style {
            fg: Some((255, 224, 158)),
            bold: true,
        },
        // Background star and hyperflare eruption: signature Hyperflare solar plasma ramp.
        b'0' => Style {
            fg: Some((132, 12, 10)),
            bold: false,
        },
        b'1' => Style {
            fg: Some((172, 20, 12)),
            bold: false,
        },
        b'2' => Style {
            fg: Some((214, 34, 14)),
            bold: false,
        },
        b'3' => Style {
            fg: Some((244, 68, 16)),
            bold: false,
        },
        b'4' => Style {
            fg: Some((255, 112, 22)),
            bold: false,
        },
        b'5' => Style {
            fg: Some((255, 158, 36)),
            bold: false,
        },
        b'6' => Style {
            fg: Some((255, 212, 82)),
            bold: true,
        },
        b'7' => Style {
            fg: Some((255, 242, 158)),
            bold: true,
        },
        b'8' => Style {
            fg: Some((255, 254, 242)),
            bold: true,
        },
        _ => Style {
            fg: None,
            bold: false,
        },
    }
}

pub(super) fn render(width: usize) -> String {
    let columns = width.min(WIDTH);
    let mut output = String::with_capacity(ROWS * (columns * 6 + 16));
    let default_style = Style {
        fg: None,
        bold: false,
    };
    for (art_line, style_line) in ART.iter().zip(STYLES.iter()) {
        // Trim trailing transparent sky cells so copy-paste and narrow terminals stay clean.
        let mut last_non_empty = 0;
        for (i, (ch, &key)) in art_line
            .chars()
            .zip(style_line.as_bytes().iter())
            .take(columns)
            .enumerate()
        {
            if ch != ' ' || key != b' ' {
                last_non_empty = i + 1;
            }
        }
        let mut active = default_style;
        for (character, &key) in art_line
            .chars()
            .zip(style_line.as_bytes().iter())
            .take(last_non_empty)
        {
            let next = palette(key);
            if next != active {
                match next.fg {
                    Some((r, g, b)) => {
                        let weight = if next.bold { 1 } else { 22 };
                        let _ = write!(output, "\x1b[{weight};38;2;{r};{g};{b}m");
                    }
                    None => output.push_str("\x1b[0m"),
                }
                active = next;
            }
            output.push(character);
        }
        if active != default_style {
            output.push_str("\x1b[0m");
        }
        output.push('\n');
    }
    output.push('\n');
    output
}

#[cfg(test)]
mod tests {
    use super::*;

    fn strip_ansi(text: &str) -> String {
        let mut out = String::new();
        let mut chars = text.chars();
        while let Some(c) = chars.next() {
            if c == '\x1b' {
                for c in chars.by_ref() {
                    if c == 'm' {
                        break;
                    }
                }
            } else {
                out.push(c);
            }
        }
        out
    }

    #[test]
    fn art_and_style_tables_have_matching_dimensions_and_valid_keys() {
        for (row, (art, styles)) in ART.iter().zip(STYLES.iter()).enumerate() {
            assert_eq!(art.chars().count(), WIDTH, "art row {row}");
            assert_eq!(styles.len(), WIDTH, "styles row {row}");
            for &b in styles.as_bytes() {
                assert!(
                    matches!(
                        b,
                        b' ' | b'W' | b'L' | b'S' | b's' | b'z' | b'a'..=b'd' | b'f' | b'g' | b'0'..=b'8'
                    ),
                    "unexpected style key {:?} on row {row}",
                    b as char
                );
            }
        }
    }

    #[test]
    fn static_banner_respects_terminal_width_and_resets_styles() {
        for width in [0, 1, 40, WIDTH, 120] {
            let rendered = render(width);
            assert_eq!(rendered.lines().count(), ROWS + 1, "width={width}");
            for line in rendered.lines() {
                let visible = strip_ansi(line);
                assert!(
                    visible.chars().count() <= width.min(WIDTH),
                    "width={width}: {visible:?}"
                );
                if line.contains("\x1b[") {
                    assert!(line.ends_with("\x1b[0m"), "unterminated SGR: {line:?}");
                }
            }
        }
    }
}
