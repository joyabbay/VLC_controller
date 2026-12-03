//! Natural-language / ASR speech-to-command parser for [`VlcCommand`].
//!
//! Pipeline:
//! 1. Normalize: lowercase, strip punctuation, collapse multi-word compounds
//!    (e.g. `"full screen"` -> `"fullscreen"`), and drop conversational filler.
//! 2. Exact rule matching (most specific intents first) with spoken English
//!    number and duration parsing (`"fifty percent"`, `"one minute thirty"`).
//! 3. Conservative Jaro-Winkler fuzzy token correction fallback for minor ASR
//!    mishearings (never applied to `Quit` for safety).

use crate::command::VlcCommand;
use crate::constants::parser::{
    FUZZY_MIN_WORD_LEN, FUZZY_THRESHOLD, MAX_VOLUME_PERCENT, RC_VOLUME_100_PERCENT,
};

/// Conversational filler and wake words dropped during normalization.
const FILLER_WORDS: &[&str] = &[
    "please", "uh", "um", "hey", "okay", "ok", "can", "you", "could", "just", "now", "vlc",
    "alexa", "jarvis", "siri", "google",
];

/// Canonical command keywords eligible for fuzzy correction in pass 2.
/// Intentionally excludes `quit`/`exit` so a misheard word never closes VLC.
const FUZZY_KEYWORDS: &[&str] = &[
    "pause",
    "resume",
    "previous",
    "volume",
    "unmute",
    "louder",
    "quieter",
    "rewind",
    "forward",
    "fullscreen",
    "faster",
    "slower",
    "normal",
];

/// Parses an ASR transcription or text phrase into a [`VlcCommand`].
///
/// Returns `None` if the input does not match any supported command.
pub fn parse_command(input: &str) -> Option<VlcCommand> {
    let tokens = normalize(input);
    if tokens.is_empty() {
        return None;
    }

    let refs: Vec<&str> = tokens.iter().map(String::as_str).collect();
    if let Some(cmd) = match_rules(&refs) {
        return Some(cmd);
    }

    // Pass 2: fuzzy-correct likely misheard command keywords and re-run rules.
    let corrected = fuzzy_correct_tokens(&refs);
    if corrected == tokens {
        return None;
    }
    let corrected_refs: Vec<&str> = corrected.iter().map(String::as_str).collect();
    match_rules(&corrected_refs)
}

/// Converts a spoken volume percentage (`0..=400`) to VLC `rc.lua`'s `0..=1024`
/// scale, where `256` corresponds to `100%`.
pub fn percent_to_rc_volume(percent: u32) -> u32 {
    let clamped = percent.min(MAX_VOLUME_PERCENT);
    (clamped * RC_VOLUME_100_PERCENT + 50) / 100
}

fn normalize(input: &str) -> Vec<String> {
    let cleaned: String = input
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == ':' {
                c.to_ascii_lowercase()
            } else {
                ' '
            }
        })
        .collect();

    let raw: Vec<&str> = cleaned
        .split_whitespace()
        .filter(|w| !FILLER_WORDS.contains(w))
        .collect();

    collapse_compounds(&raw)
}

/// Merges two-word phrases that ASR frequently splits into separate tokens.
fn collapse_compounds(tokens: &[&str]) -> Vec<String> {
    let mut out = Vec::with_capacity(tokens.len());
    let mut i = 0;
    while i < tokens.len() {
        if i + 1 < tokens.len() {
            let merged = match (tokens[i], tokens[i + 1]) {
                ("full", "screen") => Some("fullscreen"),
                ("vol", "up") => Some("volup"),
                ("vol", "down") => Some("voldown"),
                ("un", "pause") => Some("unpause"),
                ("un", "mute") => Some("unmute"),
                ("shut", "down") => Some("shutdown"),
                ("go", "to") => Some("goto"),
                _ => None,
            };
            if let Some(word) = merged {
                out.push(word.to_string());
                i += 2;
                continue;
            }
        }
        out.push(tokens[i].to_string());
        i += 1;
    }
    out
}

fn match_rules(words: &[&str]) -> Option<VlcCommand> {
    let has = |target: &str| words.contains(&target);
    let has_any = |targets: &[&str]| targets.iter().any(|t| words.contains(t));

    // 1. Volume
    if has("unmute") {
        return Some(VlcCommand::SetVolume(RC_VOLUME_100_PERCENT));
    }
    if has_any(&["mute", "silence"]) {
        return Some(VlcCommand::SetVolume(0));
    }
    if has_any(&["volup", "louder"])
        || (has_any(&["volume", "sound", "turn"]) && has_any(&["up", "higher", "increase", "raise"]))
        || (has("increase") && has_any(&["volume", "sound"]))
        || (has("raise") && has_any(&["volume", "sound"]))
    {
        return Some(VlcCommand::VolumeUp);
    }
    if has_any(&["voldown", "quieter", "softer"])
        || (has_any(&["volume", "sound", "turn"])
            && has_any(&["down", "lower", "decrease", "quieter", "softer"]))
        || (has_any(&["decrease", "lower"]) && has_any(&["volume", "sound"]))
    {
        return Some(VlcCommand::VolumeDown);
    }
    if has_any(&["volume", "sound"]) {
        if let Some(percent) = extract_first_number(words) {
            return Some(VlcCommand::SetVolume(percent_to_rc_volume(percent)));
        }
    }

    // 2. Fullscreen (checked before Quit so "exit fullscreen" does not close VLC)
    if has("fullscreen") {
        let turn_off = has_any(&["off", "exit", "leave", "close", "disable", "no", "stop", "out"]);
        return Some(VlcCommand::FullScreen(!turn_off));
    }
    if has_any(&["minimize", "windowed"]) {
        return Some(VlcCommand::FullScreen(false));
    }
    if has("maximize") {
        return Some(VlcCommand::FullScreen(true));
    }

    // 3. Seek (relative offsets checked before absolute seek, speed, and track navigation)
    let is_backward_seek =
        has_any(&["rewind", "backward", "backwards"]) || (has("back") && !has("track"));
    if is_backward_seek {
        if let Some(seconds) = parse_duration(words) {
            let clamped = i32::try_from(seconds).unwrap_or(i32::MAX);
            return Some(VlcCommand::SeekRelative(clamped.saturating_neg()));
        }
    }
    let is_forward_seek =
        has_any(&["forward", "ahead"]) || (has("skip") && !has("to") && !has("track"));
    if is_forward_seek {
        if let Some(seconds) = parse_duration(words) {
            let clamped = i32::try_from(seconds).unwrap_or(i32::MAX);
            return Some(VlcCommand::SeekRelative(clamped));
        }
    }

    let is_seek_phrase = has_any(&["seek", "jump", "goto"]) || (has("skip") && has("to"));
    if is_seek_phrase {
        if let Some(seconds) = parse_duration(words) {
            return Some(VlcCommand::Seek(seconds));
        }
    }

    // 4. Playback speed
    if has("faster")
        || (has("speed") && has_any(&["up", "increase", "double"]))
        || (has("fast") && has("forward"))
    {
        return Some(VlcCommand::Faster);
    }
    if has("slower") || (has("slow") && has("down")) || (has("speed") && has_any(&["down", "decrease", "half"])) {
        return Some(VlcCommand::Slower);
    }
    if has("normal") || (has("speed") && has_any(&["reset", "regular", "default"])) {
        return Some(VlcCommand::NormalSpeed);
    }

    // 5. Track navigation (checked before Play so "play next" -> Next)
    if has_any(&["next", "skip", "necks"]) {
        return Some(VlcCommand::Next);
    }
    if has_any(&["previous", "prev", "back", "last"]) {
        return Some(VlcCommand::Previous);
    }

    // 6. Playback state
    if has_any(&["unpause", "resume", "continue"]) {
        return Some(VlcCommand::Play);
    }
    if has_any(&["pause", "paws", "pose", "stop", "hold", "freeze"]) {
        return Some(VlcCommand::Pause);
    }
    if has_any(&["play", "start"]) {
        return Some(VlcCommand::Play);
    }

    // 7. Quit (exact match only; never fuzzy-matched)
    if has_any(&["quit", "exit", "shutdown", "close"]) {
        return Some(VlcCommand::Quit);
    }

    None
}

fn fuzzy_correct_tokens(words: &[&str]) -> Vec<String> {
    words
        .iter()
        .map(|&word| {
            if word.len() < FUZZY_MIN_WORD_LEN || word.chars().all(|c| c.is_ascii_digit()) {
                return word.to_string();
            }

            let best = FUZZY_KEYWORDS
                .iter()
                .map(|&kw| (kw, jaro_winkler(word, kw)))
                .max_by(|a, b| a.1.total_cmp(&b.1));

            match best {
                Some((kw, score)) if score >= FUZZY_THRESHOLD => kw.to_string(),
                _ => word.to_string(),
            }
        })
        .collect()
}

/// Computes the Jaro-Winkler similarity between two ASCII strings in `[0.0, 1.0]`.
fn jaro_winkler(a: &str, b: &str) -> f64 {
    if a == b {
        return 1.0;
    }
    let a_chars: Vec<char> = a.chars().collect();
    let b_chars: Vec<char> = b.chars().collect();
    let a_len = a_chars.len();
    let b_len = b_chars.len();
    if a_len == 0 || b_len == 0 {
        return 0.0;
    }

    let match_dist = (a_len.max(b_len) / 2).saturating_sub(1);
    let mut a_matched = vec![false; a_len];
    let mut b_matched = vec![false; b_len];
    let mut matches = 0usize;

    for (i, &ac) in a_chars.iter().enumerate() {
        let start = i.saturating_sub(match_dist);
        let end = (i + match_dist + 1).min(b_len);
        for j in start..end {
            if !b_matched[j] && b_chars[j] == ac {
                a_matched[i] = true;
                b_matched[j] = true;
                matches += 1;
                break;
            }
        }
    }

    if matches == 0 {
        return 0.0;
    }

    let mut transpositions = 0usize;
    let mut k = 0usize;
    for (i, &matched) in a_matched.iter().enumerate() {
        if !matched {
            continue;
        }
        while !b_matched[k] {
            k += 1;
        }
        if a_chars[i] != b_chars[k] {
            transpositions += 1;
        }
        k += 1;
    }

    let m = matches as f64;
    let jaro =
        (m / a_len as f64 + m / b_len as f64 + (m - (transpositions as f64) / 2.0) / m) / 3.0;

    let prefix = a_chars
        .iter()
        .zip(b_chars.iter())
        .take(4)
        .take_while(|(x, y)| x == y)
        .count();

    jaro + (prefix as f64) * 0.1 * (1.0 - jaro)
}

#[derive(Clone, Copy)]
enum TimeUnit {
    Hour,
    Minute,
    Second,
}

impl TimeUnit {
    fn seconds(self) -> u32 {
        match self {
            Self::Hour => 3600,
            Self::Minute => 60,
            Self::Second => 1,
        }
    }
}

fn parse_time_unit(word: &str) -> Option<TimeUnit> {
    match word {
        "hour" | "hours" | "hr" | "hrs" => Some(TimeUnit::Hour),
        "minute" | "minutes" | "min" | "mins" => Some(TimeUnit::Minute),
        "second" | "seconds" | "sec" | "secs" => Some(TimeUnit::Second),
        _ => None,
    }
}

/// Parses a duration in seconds from tokens, supporting `MM:SS`, `HH:MM:SS`,
/// spoken numbers (`"ninety"`), and compound durations (`"one minute thirty"`).
fn parse_duration(tokens: &[&str]) -> Option<u32> {
    for &tok in tokens {
        if tok.contains(':') {
            if let Some(secs) = parse_colon_timestamp(tok) {
                return Some(secs);
            }
        }
    }

    let mut total_secs = 0u32;
    let mut found = false;
    let mut last_unit: Option<TimeUnit> = None;
    let mut i = 0;

    while i < tokens.len() {
        if matches!(tokens[i], "a" | "an") && i + 1 < tokens.len() {
            if let Some(unit) = parse_time_unit(tokens[i + 1]) {
                total_secs = total_secs.saturating_add(unit.seconds());
                last_unit = Some(unit);
                found = true;
                i += 2;
                continue;
            }
        }

        if let Some((val, next_i)) = parse_number_at(tokens, i) {
            if next_i < tokens.len() {
                if let Some(unit) = parse_time_unit(tokens[next_i]) {
                    total_secs = total_secs.saturating_add(val.saturating_mul(unit.seconds()));
                    last_unit = Some(unit);
                    found = true;
                    i = next_i + 1;
                    continue;
                }
            }

            let implied_unit = match last_unit {
                Some(TimeUnit::Hour) => TimeUnit::Minute,
                Some(TimeUnit::Minute) | Some(TimeUnit::Second) | None => TimeUnit::Second,
            };
            total_secs = total_secs.saturating_add(val.saturating_mul(implied_unit.seconds()));
            last_unit = Some(implied_unit);
            found = true;
            i = next_i;
            continue;
        }

        i += 1;
    }

    found.then_some(total_secs)
}

fn parse_colon_timestamp(token: &str) -> Option<u32> {
    let parts: Vec<u32> = token
        .split(':')
        .map(|p| p.parse::<u32>().ok())
        .collect::<Option<Vec<_>>>()?;

    match parts.as_slice() {
        [m, s] => Some(m.saturating_mul(60).saturating_add(*s)),
        [h, m, s] => Some(
            h.saturating_mul(3600)
                .saturating_add(m.saturating_mul(60))
                .saturating_add(*s),
        ),
        _ => None,
    }
}

fn extract_first_number(tokens: &[&str]) -> Option<u32> {
    for i in 0..tokens.len() {
        if let Some((val, _)) = parse_number_at(tokens, i) {
            return Some(val);
        }
    }
    None
}

/// Parses a single numeric expression (digits or English number words) starting
/// at `tokens[start]`, returning `(value, next_index)`.
fn parse_number_at(tokens: &[&str], start: usize) -> Option<(u32, usize)> {
    let first = *tokens.get(start)?;

    if let Ok(n) = first.parse::<u32>() {
        return Some((n, start + 1));
    }

    let mut total = 0u32;
    let mut current = 0u32;
    let mut consumed = false;
    let mut i = start;

    // Support "a hundred" / "a thousand".
    if matches!(first, "a" | "an")
        && matches!(tokens.get(start + 1).copied(), Some("hundred" | "thousand"))
    {
        current = 1;
        i = start + 1;
    }

    while i < tokens.len() {
        let word = tokens[i];
        if word == "and" {
            if consumed && tokens.get(i + 1).is_some_and(|w| is_number_word(w)) {
                i += 1;
                continue;
            }
            break;
        }

        if let Some(v) = word_to_small_number(word) {
            current = current.saturating_add(v);
            consumed = true;
            i += 1;
        } else if word == "hundred" {
            current = if current == 0 {
                100
            } else {
                current.saturating_mul(100)
            };
            consumed = true;
            i += 1;
        } else if word == "thousand" {
            let scaled = if current == 0 {
                1000
            } else {
                current.saturating_mul(1000)
            };
            total = total.saturating_add(scaled);
            current = 0;
            consumed = true;
            i += 1;
        } else {
            break;
        }
    }

    consumed.then_some((total.saturating_add(current), i))
}

fn is_number_word(word: &str) -> bool {
    word_to_small_number(word).is_some() || matches!(word, "hundred" | "thousand")
}

fn word_to_small_number(word: &str) -> Option<u32> {
    Some(match word {
        "zero" => 0,
        "one" => 1,
        "two" => 2,
        "three" => 3,
        "four" => 4,
        "five" => 5,
        "six" => 6,
        "seven" => 7,
        "eight" => 8,
        "nine" => 9,
        "ten" => 10,
        "eleven" => 11,
        "twelve" => 12,
        "thirteen" => 13,
        "fourteen" => 14,
        "fifteen" => 15,
        "sixteen" => 16,
        "seventeen" => 17,
        "eighteen" => 18,
        "nineteen" => 19,
        "twenty" => 20,
        "thirty" => 30,
        "forty" => 40,
        "fifty" => 50,
        "sixty" => 60,
        "seventy" => 70,
        "eighty" => 80,
        "ninety" => 90,
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_playback_and_navigation_commands() {
        let cases = [
            ("PLAY", Some(VlcCommand::Play)),
            ("ALEXA PAUSE", Some(VlcCommand::Pause)),
            ("ALEXA SET VOLUME TO FIFTY", Some(VlcCommand::SetVolume(128))),
            ("please resume", Some(VlcCommand::Play)),
            ("unpause", Some(VlcCommand::Play)),
            ("UN PAUSE", Some(VlcCommand::Play)),
            ("PAUSE", Some(VlcCommand::Pause)),
            ("stop the video", Some(VlcCommand::Pause)),
            ("NEXT", Some(VlcCommand::Next)),
            ("PLAY NEXT", Some(VlcCommand::Next)),
            ("skip", Some(VlcCommand::Next)),
            ("PREVIOUS", Some(VlcCommand::Previous)),
            ("PLAY PREVIOUS TRACK", Some(VlcCommand::Previous)),
            ("go back", Some(VlcCommand::Previous)),
        ];

        for (input, expected) in cases {
            assert_eq!(parse_command(input), expected, "input: {input:?}");
        }
    }

    #[test]
    fn parses_volume_commands_and_percentages() {
        let cases = [
            ("VOLUME UP", Some(VlcCommand::VolumeUp)),
            ("TURN IT UP", Some(VlcCommand::VolumeUp)),
            ("LOUDER PLEASE", Some(VlcCommand::VolumeUp)),
            ("vol up", Some(VlcCommand::VolumeUp)),
            ("VOLUME DOWN", Some(VlcCommand::VolumeDown)),
            ("TURN IT DOWN", Some(VlcCommand::VolumeDown)),
            ("QUIETER", Some(VlcCommand::VolumeDown)),
            ("MUTE", Some(VlcCommand::SetVolume(0))),
            ("UNMUTE", Some(VlcCommand::SetVolume(256))),
            ("UN MUTE", Some(VlcCommand::SetVolume(256))),
            ("JARVIS UN MUTE PLEASE", Some(VlcCommand::SetVolume(256))),
            ("SET VOLUME TO ZERO", Some(VlcCommand::SetVolume(0))),
            ("SET VOLUME TO FIFTY PERCENT", Some(VlcCommand::SetVolume(128))),
            ("VOLUME SEVENTY FIVE", Some(VlcCommand::SetVolume(192))),
            ("VOLUME ONE HUNDRED", Some(VlcCommand::SetVolume(256))),
            ("VOLUME TWO HUNDRED PERCENT", Some(VlcCommand::SetVolume(512))),
            ("volume 50", Some(VlcCommand::SetVolume(128))),
            ("volume 500", Some(VlcCommand::SetVolume(1024))), // clamped at 400%
        ];

        for (input, expected) in cases {
            assert_eq!(parse_command(input), expected, "input: {input:?}");
        }
    }

    #[test]
    fn parses_seek_numbers_and_durations() {
        let cases = [
            ("SEEK ZERO", Some(VlcCommand::Seek(0))),
            ("SEEK THIRTY", Some(VlcCommand::Seek(30))),
            ("SEEK FORTY FIVE SECONDS", Some(VlcCommand::Seek(45))),
            ("SEEK A MINUTE", Some(VlcCommand::Seek(60))),
            ("SEEK ONE MINUTE THIRTY", Some(VlcCommand::Seek(90))),
            (
                "GO TO TWO MINUTES AND FIVE SECONDS",
                Some(VlcCommand::Seek(125)),
            ),
            ("SKIP TO ONE MINUTE TWENTY", Some(VlcCommand::Seek(80))),
            ("JUMP TO ONE HOUR THIRTY", Some(VlcCommand::Seek(5400))),
            (
                "SEEK ONE HOUR TWO MINUTES FIVE SECONDS",
                Some(VlcCommand::Seek(3725)),
            ),
            ("seek 1:30", Some(VlcCommand::Seek(90))),
            ("seek 1:02:03", Some(VlcCommand::Seek(3723))),
            ("SKIP TEN SECONDS", Some(VlcCommand::SeekRelative(10))),
            ("SKIP FORWARD THIRTY SECONDS", Some(VlcCommand::SeekRelative(30))),
            ("FAST FORWARD ONE MINUTE", Some(VlcCommand::SeekRelative(60))),
            ("REWIND FIFTEEN SECONDS", Some(VlcCommand::SeekRelative(-15))),
            ("GO BACK THIRTY SECONDS", Some(VlcCommand::SeekRelative(-30))),
            ("SEEK", None),
        ];

        for (input, expected) in cases {
            assert_eq!(parse_command(input), expected, "input: {input:?}");
        }

        assert_eq!(VlcCommand::SeekRelative(10).to_string(), "seek +10");
        assert_eq!(VlcCommand::SeekRelative(-30).to_string(), "seek -30");
    }

    #[test]
    fn parses_fullscreen_speed_and_quit() {
        let cases = [
            ("FULL SCREEN", Some(VlcCommand::FullScreen(true))),
            ("FULL SCREEN ON", Some(VlcCommand::FullScreen(true))),
            ("FULLSCREEN OFF", Some(VlcCommand::FullScreen(false))),
            ("EXIT FULL SCREEN", Some(VlcCommand::FullScreen(false))),
            ("LEAVE FULLSCREEN", Some(VlcCommand::FullScreen(false))),
            ("MINIMIZE", Some(VlcCommand::FullScreen(false))),
            ("FASTER", Some(VlcCommand::Faster)),
            ("SPEED UP", Some(VlcCommand::Faster)),
            ("SLOWER", Some(VlcCommand::Slower)),
            ("SLOW DOWN", Some(VlcCommand::Slower)),
            ("NORMAL SPEED", Some(VlcCommand::NormalSpeed)),
            ("RESET SPEED", Some(VlcCommand::NormalSpeed)),
            ("QUIT", Some(VlcCommand::Quit)),
            ("SHUT DOWN", Some(VlcCommand::Quit)),
        ];

        for (input, expected) in cases {
            assert_eq!(parse_command(input), expected, "input: {input:?}");
        }
    }

    #[test]
    fn handles_asr_mishearings_without_false_positives() {
        let cases = [
            // Known phonetic homophones
            ("POSE", Some(VlcCommand::Pause)),
            ("PAWS", Some(VlcCommand::Pause)),
            ("NECKS", Some(VlcCommand::Next)),
            // Fuzzy Jaro-Winkler corrections
            ("PAUZE", Some(VlcCommand::Pause)),
            ("VALUME FIFTY", Some(VlcCommand::SetVolume(128))),
            ("FULLSCREAM OFF", Some(VlcCommand::FullScreen(false))),
            ("FOSTER", Some(VlcCommand::Faster)),
            ("PREVIUS", Some(VlcCommand::Previous)),
            // Must NOT falsely match unrelated words or fuzzy-trigger Quit
            ("QUITE", None),
            ("QUICK", None),
            ("CAUSE", None),
            ("FLOWER", None),
            ("HELLO HOW ARE YOU", None),
            ("", None),
            ("   ", None),
        ];

        for (input, expected) in cases {
            assert_eq!(
                VlcCommand::from_speech(input),
                expected,
                "input: {input:?}"
            );
        }
    }
}
