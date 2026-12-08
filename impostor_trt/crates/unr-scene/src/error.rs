//! Errors of the scene crate: a message with the file, line and column it refers to.
use std::fmt;
use std::path::PathBuf;

/// What went wrong while reading or writing a scene, with a position when there is one (`line` 0 = no position).
#[derive(Debug, Clone)]
pub struct SceneError {
    /// the file, when known
    pub path: Option<PathBuf>,
    /// 1-based line, 0 when the error has no position
    pub line: usize,
    /// 1-based column
    pub col: usize,
    /// what is wrong
    pub message: String,
}

impl SceneError {
    /// An error without a position.
    pub fn msg(m: impl Into<String>) -> Self {
        Self { path: None, line: 0, col: 0, message: m.into() }
    }

    /// An error at byte `offset` of `text`.
    pub fn at(path: Option<PathBuf>, text: &str, offset: usize, m: impl Into<String>) -> Self {
        let (line, col) = line_col(text, offset);
        Self { path, line, col, message: m.into() }
    }

    /// The same error attributed to a file.
    pub fn in_file(mut self, path: Option<PathBuf>) -> Self {
        if self.path.is_none() {
            self.path = path;
        }
        self
    }
}

/// 1-based (line, column) of a byte offset.
pub fn line_col(text: &str, offset: usize) -> (usize, usize) {
    let mut off = offset.min(text.len());
    while off > 0 && !text.is_char_boundary(off) {
        off -= 1;
    }
    let pre = &text[..off];
    let line = pre.matches('\n').count() + 1;
    let col = pre.rsplit('\n').next().map_or(0, |l| l.chars().count()) + 1;
    (line, col)
}

impl fmt::Display for SceneError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match (&self.path, self.line) {
            (Some(p), 0) => write!(f, "{}: {}", p.display(), self.message),
            (Some(p), l) => write!(f, "{}:{}:{}: {}", p.display(), l, self.col, self.message),
            (None, 0) => write!(f, "{}", self.message),
            (None, l) => write!(f, "line {}, column {}: {}", l, self.col, self.message),
        }
    }
}

impl std::error::Error for SceneError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn positions_are_one_based() {
        let t = "ab\ncde\nf";
        assert_eq!(line_col(t, 0), (1, 1));
        assert_eq!(line_col(t, 4), (2, 2));
        assert_eq!(line_col(t, 7), (3, 1));
        assert_eq!(line_col(t, 999), (3, 2));
    }
}
