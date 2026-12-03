use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VlcCommand {
    Play,
    Pause,
    Next,
    Previous,

    SetVolume(u32),
    VolumeUp,
    VolumeDown,

    Seek(u32),
    SeekRelative(i32),

    FullScreen(bool),

    Faster,
    Slower,
    NormalSpeed,

    Quit,
}

impl VlcCommand {
    /// Parses a raw ASR transcription or natural-language command string into a [`VlcCommand`].
    pub fn from_speech(text: &str) -> Option<Self> {
        crate::parser::parse_command(text)
    }
}

impl fmt::Display for VlcCommand {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            // Playback
            Self::Play => write!(f, "play"),
            Self::Pause => write!(f, "pause"),
            Self::Next => write!(f, "next"),
            Self::Previous => write!(f, "prev"),

            // Volume: rc.lua uses 0..=1024, where 256 is 100%.
            Self::SetVolume(volume) => write!(f, "volume {volume}"),
            Self::VolumeUp => write!(f, "volup"),
            Self::VolumeDown => write!(f, "voldown"),

            // rc.lua's `seek` takes an absolute position in seconds or a signed `+N`/`-N` offset.
            Self::Seek(seconds) => write!(f, "seek {seconds}"),
            Self::SeekRelative(offset) => write!(f, "seek {offset:+}"),

            // `fullscreen` can either toggle or take on/off.
            Self::FullScreen(true) => write!(f, "fullscreen on"),
            Self::FullScreen(false) => write!(f, "fullscreen off"),

            // rc.lua only exposes faster/slower/normal, not an arbitrary rate.
            Self::Faster => write!(f, "faster"),
            Self::Slower => write!(f, "slower"),
            Self::NormalSpeed => write!(f, "normal"),

            Self::Quit => write!(f, "quit"),
        }
    }
}
