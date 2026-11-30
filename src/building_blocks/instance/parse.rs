//! Shared scaffold for line-oriented instance-file parsers.
//!
//! Every instance loader needs the same plumbing: open the file, iterate lines
//! with 1-based numbering, and wrap IO/token failures in
//! [`OptError::FileLoad`] with path and line context. [`InstanceLines`] holds
//! that plumbing in one place; the per-format parsing stays in each problem's
//! `load_file`.

use crate::error::OptError;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

/// Line-by-line reader for instance files that converts failures into
/// [`OptError::FileLoad`] with path/line context.
#[derive(Debug)]
pub struct InstanceLines {
    path: String,
    lines: std::io::Lines<BufReader<File>>,
    line_num: usize,
}

impl InstanceLines {
    /// Opens `path`.
    ///
    /// # Errors
    ///
    /// Returns [`OptError::FileLoad`] at line 0 if the file cannot be opened.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, OptError> {
        let path_display = path.as_ref().display().to_string();
        let file = File::open(path.as_ref()).map_err(|e| OptError::FileLoad {
            path: path_display.clone(),
            line: 0,
            detail: format!("failed to open file: {e}"),
        })?;
        Ok(Self {
            path: path_display,
            lines: BufReader::new(file).lines(),
            line_num: 0,
        })
    }

    /// Builds a `FileLoad` error at the current line.
    pub fn err(&self, detail: impl Into<String>) -> OptError {
        self.err_at(self.line_num, detail)
    }

    /// Builds a `FileLoad` error at an explicit line (for parsers that buffer
    /// tokens with their line numbers before interpreting them).
    pub fn err_at(&self, line: usize, detail: impl Into<String>) -> OptError {
        OptError::FileLoad {
            path: self.path.clone(),
            line,
            detail: detail.into(),
        }
    }

    /// Current 1-based line number (0 before the first `next_line` call).
    pub fn line_num(&self) -> usize {
        self.line_num
    }

    /// Returns the next line (advancing the line counter), or `None` at EOF.
    ///
    /// # Errors
    ///
    /// Returns [`OptError::FileLoad`] at that line if it cannot be read, as
    /// when it is not valid UTF-8.
    pub fn next_line(&mut self) -> Result<Option<String>, OptError> {
        self.line_num += 1;
        match self.lines.next() {
            None => Ok(None),
            Some(Ok(line)) => Ok(Some(line)),
            Some(Err(e)) => Err(self.err(format!("failed to read line: {e}"))),
        }
    }

    /// Returns the next line whose content is not blank, or `None` at EOF.
    ///
    /// # Errors
    ///
    /// As [`next_line`](Self::next_line).
    pub fn next_data_line(&mut self) -> Result<Option<String>, OptError> {
        while let Some(line) = self.next_line()? {
            if !line.trim().is_empty() {
                return Ok(Some(line));
            }
        }
        Ok(None)
    }

    /// Parses the next whitespace token from `tokens` as `T`.
    /// `what` names the token in the error message.
    ///
    /// # Errors
    ///
    /// Returns [`OptError::FileLoad`] at the current line if `tokens` has no
    /// token left or the token does not parse as `T`.
    pub fn parse_next<'s, T>(
        &self,
        tokens: &mut impl Iterator<Item = &'s str>,
        what: &str,
    ) -> Result<T, OptError>
    where
        T: std::str::FromStr,
        T::Err: std::fmt::Display,
    {
        let token = tokens
            .next()
            .ok_or_else(|| self.err(format!("expected {what}, but it is missing")))?;
        token
            .parse::<T>()
            .map_err(|e| self.err(format!("failed to parse {what}: {e}")))
    }
}

impl InstanceLines {
    /// Reads the rest of the file as whitespace tokens, each with its line,
    /// for formats that wrap a row over lines as they please.
    ///
    /// # Errors
    ///
    /// As [`next_line`](Self::next_line), for any line of the rest of the file.
    pub fn into_tokens(mut self) -> Result<InstanceTokens, OptError> {
        let mut tokens = Vec::new();
        while let Some(line) = self.next_line()? {
            let line_num = self.line_num;
            tokens.extend(line.split_whitespace().map(|t| (line_num, t.to_string())));
        }
        Ok(InstanceTokens {
            lines: self,
            tokens: tokens.into_iter(),
        })
    }
}

/// The tokens of an instance file, read in order, each error naming the line
/// its token came from.
#[derive(Debug)]
pub struct InstanceTokens {
    lines: InstanceLines,
    tokens: std::vec::IntoIter<(usize, String)>,
}

impl InstanceTokens {
    /// Parses the next token as `T`. `what` names it in the error message.
    ///
    /// # Errors
    ///
    /// Returns [`OptError::FileLoad`] at line 0 if no token is left, and at the
    /// token's line if it does not parse as `T`.
    pub fn next<T>(&mut self, what: &str) -> Result<T, OptError>
    where
        T: std::str::FromStr,
        T::Err: std::fmt::Display,
    {
        let (line, token) = self.tokens.next().ok_or_else(|| {
            self.lines
                .err_at(0, format!("unexpected end of file, expected {what}"))
        })?;
        token.parse::<T>().map_err(|e| {
            self.lines
                .err_at(line, format!("failed to parse {what} '{token}': {e}"))
        })
    }

    /// Checks that no token is left over.
    ///
    /// # Errors
    ///
    /// Returns [`OptError::FileLoad`] at the line of the first token left over.
    pub fn expect_end(&mut self) -> Result<(), OptError> {
        match self.tokens.next() {
            None => Ok(()),
            Some((line, token)) => Err(self
                .lines
                .err_at(line, format!("unexpected value '{token}' at the end"))),
        }
    }

    /// Builds a `FileLoad` error about the file as a whole.
    pub fn err(&self, detail: impl Into<String>) -> OptError {
        self.lines.err_at(0, detail)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Handed out once per call, so two concurrent tests never build the same
    /// path. A wall-clock suffix would not do that job, because the clock is quantized
    /// (1 us on macOS), so two tests entering `write_tmp` in the same
    /// microsecond would still collide and read each other's file.
    static TEMP_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

    /// Writes `content` to a unique temp file and returns its path.
    fn write_tmp(content: &str) -> std::path::PathBuf {
        use std::io::Write;
        let mut path = std::env::temp_dir();
        path.push(format!(
            "optopus_parse_test_{}_{}.txt",
            std::process::id(),
            TEMP_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        let mut f = std::fs::File::create(&path).unwrap();
        f.write_all(content.as_bytes()).unwrap();
        path
    }

    #[test]
    fn open_missing_file_reports_line_zero() {
        let err = InstanceLines::open("/nonexistent/optopus/foo.txt").unwrap_err();
        match err {
            OptError::FileLoad { line, .. } => assert_eq!(line, 0),
            other => panic!("unexpected error: {other}"),
        }
    }

    #[test]
    fn next_data_line_skips_blank_lines_and_tracks_numbers() {
        let path = write_tmp("a\n\n  \nb\n");
        let mut lines = InstanceLines::open(&path).unwrap();
        assert_eq!(lines.next_data_line().unwrap().as_deref(), Some("a"));
        assert_eq!(lines.line_num(), 1);
        assert_eq!(lines.next_data_line().unwrap().as_deref(), Some("b"));
        assert_eq!(lines.line_num(), 4);
        assert_eq!(lines.next_data_line().unwrap(), None);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn parse_next_reports_line_number_of_bad_token() {
        let path = write_tmp("1 2\n3 oops\n");
        let mut lines = InstanceLines::open(&path).unwrap();
        lines.next_line().unwrap();
        let line = lines.next_line().unwrap().unwrap();
        let mut tokens = line.split_whitespace();
        let _: usize = lines.parse_next(&mut tokens, "first value").unwrap();
        let err = lines
            .parse_next::<usize>(&mut tokens, "second value")
            .unwrap_err();
        match err {
            OptError::FileLoad { line, detail, .. } => {
                assert_eq!(line, 2);
                assert!(detail.contains("second value"), "{detail}");
            }
            other => panic!("unexpected error: {other}"),
        }
    }
}
