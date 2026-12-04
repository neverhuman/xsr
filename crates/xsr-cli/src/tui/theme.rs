//! 5 studio-grade color themes for `xsr tui` mirroring `isosyll`'s palette system.

use ratatui::style::{Color, Modifier, Style};

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum ThemeKind {
    #[default]
    Obsidian,
    Ember,
    Phosphor,
    Paper,
    HighContrast,
}

impl ThemeKind {
    pub const ALL: [Self; 5] = [
        Self::Obsidian,
        Self::Ember,
        Self::Phosphor,
        Self::Paper,
        Self::HighContrast,
    ];

    pub fn next(self) -> Self {
        let i = Self::ALL.iter().position(|&t| t == self).unwrap_or(0);
        Self::ALL[(i + 1) % Self::ALL.len()]
    }

    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "obsidian" | "default" => Ok(Self::Obsidian),
            "ember" => Ok(Self::Ember),
            "phosphor" | "crt" => Ok(Self::Phosphor),
            "paper" | "light" => Ok(Self::Paper),
            "high-contrast" | "hc" => Ok(Self::HighContrast),
            other => Err(format!(
                "--theme must be obsidian|ember|phosphor|paper|high-contrast (got '{other}')"
            )),
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Obsidian => "Obsidian",
            Self::Ember => "Ember",
            Self::Phosphor => "Phosphor",
            Self::Paper => "Paper",
            Self::HighContrast => "High-Contrast",
        }
    }

    pub fn palette(self) -> Palette {
        match self {
            Self::Obsidian => Palette {
                bg: Color::Rgb(13, 17, 23),
                panel_bg: Color::Rgb(20, 26, 36),
                fg: Color::Rgb(232, 238, 248),
                muted: Color::Rgb(130, 146, 170),
                border: Color::Rgb(54, 72, 98),
                accent: Color::Rgb(56, 189, 248),
                accent2: Color::Rgb(167, 139, 250),
                ok: Color::Rgb(52, 211, 153),
                warn: Color::Rgb(251, 191, 36),
                err: Color::Rgb(248, 113, 113),
                wave_lo: Color::Rgb(34, 211, 238),
                wave_mid: Color::Rgb(52, 211, 153),
                wave_hi: Color::Rgb(244, 114, 182),
            },
            Self::Ember => Palette {
                bg: Color::Rgb(20, 15, 13),
                panel_bg: Color::Rgb(31, 23, 20),
                fg: Color::Rgb(250, 240, 230),
                muted: Color::Rgb(168, 138, 122),
                border: Color::Rgb(92, 61, 48),
                accent: Color::Rgb(251, 146, 60),
                accent2: Color::Rgb(244, 114, 182),
                ok: Color::Rgb(134, 239, 172),
                warn: Color::Rgb(250, 204, 21),
                err: Color::Rgb(248, 113, 113),
                wave_lo: Color::Rgb(251, 191, 36),
                wave_mid: Color::Rgb(251, 146, 60),
                wave_hi: Color::Rgb(244, 63, 94),
            },
            Self::Phosphor => Palette {
                bg: Color::Rgb(6, 15, 10),
                panel_bg: Color::Rgb(10, 24, 16),
                fg: Color::Rgb(187, 247, 208),
                muted: Color::Rgb(74, 160, 110),
                border: Color::Rgb(34, 110, 68),
                accent: Color::Rgb(52, 211, 153),
                accent2: Color::Rgb(163, 230, 53),
                ok: Color::Rgb(74, 222, 128),
                warn: Color::Rgb(250, 204, 21),
                err: Color::Rgb(251, 113, 133),
                wave_lo: Color::Rgb(34, 197, 94),
                wave_mid: Color::Rgb(74, 222, 128),
                wave_hi: Color::Rgb(190, 242, 100),
            },
            Self::Paper => Palette {
                bg: Color::Rgb(248, 250, 252),
                panel_bg: Color::Rgb(255, 255, 255),
                fg: Color::Rgb(15, 23, 42),
                muted: Color::Rgb(100, 116, 139),
                border: Color::Rgb(203, 213, 225),
                accent: Color::Rgb(2, 132, 199),
                accent2: Color::Rgb(124, 58, 237),
                ok: Color::Rgb(5, 150, 105),
                warn: Color::Rgb(217, 119, 6),
                err: Color::Rgb(220, 38, 38),
                wave_lo: Color::Rgb(14, 165, 233),
                wave_mid: Color::Rgb(16, 185, 129),
                wave_hi: Color::Rgb(225, 29, 72),
            },
            Self::HighContrast => Palette {
                bg: Color::Black,
                panel_bg: Color::Black,
                fg: Color::White,
                muted: Color::Gray,
                border: Color::Cyan,
                accent: Color::Yellow,
                accent2: Color::Magenta,
                ok: Color::LightGreen,
                warn: Color::Yellow,
                err: Color::LightRed,
                wave_lo: Color::Cyan,
                wave_mid: Color::LightGreen,
                wave_hi: Color::Yellow,
            },
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Palette {
    pub bg: Color,
    pub panel_bg: Color,
    pub fg: Color,
    pub muted: Color,
    pub border: Color,
    pub accent: Color,
    pub accent2: Color,
    pub ok: Color,
    pub warn: Color,
    pub err: Color,
    pub wave_lo: Color,
    pub wave_mid: Color,
    pub wave_hi: Color,
}

impl Palette {
    pub fn title_style(&self) -> Style {
        Style::default()
            .fg(self.accent)
            .add_modifier(Modifier::BOLD)
    }

    pub fn border_style(&self) -> Style {
        Style::default().fg(self.border)
    }

    pub fn ttfa_color(&self, ms: f64) -> Color {
        if ms <= 15.0 {
            self.ok
        } else if ms <= 50.0 {
            self.warn
        } else {
            self.err
        }
    }

    pub fn rtf_color(&self, rtf: f64) -> Color {
        if rtf >= 25.0 {
            self.ok
        } else if rtf >= 5.0 {
            self.accent
        } else if rtf >= 1.0 {
            self.warn
        } else {
            self.err
        }
    }
}
