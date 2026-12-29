//! Why `vlab` gives no answer, in a form that a program can tell apart.

use std::fmt;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// The command or one of its values is wrong.
    Usage,
    /// A file is missing, damaged, or holds something the reader does not know.
    File,
    /// The sequence was read, but the simulator does not cover it.
    Refused,
    /// The outcome still depends on how it was worked out.
    Unsettled,
}

impl Kind {
    /// The code in the JSON output. Other programs rely on it.
    pub fn code(self) -> &'static str {
        match self {
            Kind::Usage => "usage",
            Kind::File => "file",
            Kind::Refused => "refused",
            Kind::Unsettled => "unsettled",
        }
    }

    /// Turns a message into an error of this kind.
    pub fn error(self, message: impl Into<String>) -> Error {
        Error { kind: self, message: message.into() }
    }
}

#[derive(Clone, Debug)]
pub struct Error {
    pub kind: Kind,
    pub message: String,
}

impl Error {
    /// Prepend contextual information while preserving the structured [`Kind`].
    pub fn context(mut self, ctx: impl fmt::Display) -> Self {
        self.message = format!("{ctx}: {}", self.message);
        self
    }

    /// Clone this error with added contextual prefix.
    pub fn with_context(&self, ctx: impl fmt::Display) -> Self {
        Self { kind: self.kind, message: format!("{ctx}: {}", self.message) }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for Error {}
