//! Tags: words attached to moments of a recording, in the timestamp CSV's
//! third column (`timestamp,frameID,tags`, several separated by `;`).
//! The tags known to the system (the tag bar's list, in its order) are in
//! `tags.txt`, one per line (not versioned).

use std::path::Path;

pub const HEADER: &str = "timestamp,frameID,tags";
const FILE: &str = "tags.txt";

/// A tag as stored: no CSV or list separators, single spaces.
pub fn clean(s: &str) -> String {
    s.split(|c: char| c == ',' || c == ';' || c == '"' || c.is_whitespace()).filter(|w| !w.is_empty()).collect::<Vec<_>>().join(" ")
}

/// The known tags, in the bar's order.
pub fn load() -> Vec<String> {
    let text = std::fs::read_to_string(FILE).unwrap_or_default();
    let mut v: Vec<String> = Vec::new();
    for t in text.lines().map(clean).filter(|t| !t.is_empty()) {
        if !v.contains(&t) {
            v.push(t);
        }
    }
    v
}

pub fn save(tags: &[String]) -> Result<(), String> {
    let mut text = tags.join("\n");
    text.push('\n');
    std::fs::write(FILE, text).map_err(|e| format!("{FILE}: {e}"))
}

/// The completion of `typed` among `known`: a tag starting with it (case
/// ignored), else one containing it. None for an exact or empty input.
pub fn complete<'a>(known: &'a [String], typed: &str) -> Option<&'a str> {
    let q = typed.trim().to_lowercase();
    if q.is_empty() {
        return None;
    }
    let low = |t: &String| t.to_lowercase();
    if known.iter().any(|t| low(t) == q) {
        return None;
    }
    known.iter().find(|t| low(t).starts_with(&q)).or_else(|| known.iter().find(|t| low(t).contains(&q))).map(|s| s.as_str())
}

/// Tags of a CSV line's third column.
fn of_line(line: &str) -> Vec<String> {
    line.splitn(3, ',').nth(2).map_or(Vec::new(), |c| c.split(';').map(str::trim).filter(|t| !t.is_empty()).map(String::from).collect())
}

/// Tagged frames of a recording: (row = frame index, its tags).
pub fn read(csv: &Path) -> Vec<(usize, Vec<String>)> {
    let text = std::fs::read_to_string(csv).unwrap_or_default();
    text.lines().skip(1).enumerate().map(|(i, l)| (i, of_line(l))).filter(|(_, t)| !t.is_empty()).collect()
}

/// Add (`add`) or remove a tag on the `row`-th frame of a stopped
/// recording's CSV. The file is rewritten in one step (temporary + rename).
pub fn edit(csv: &Path, row: usize, tag: &str, add: bool) -> Result<(), String> {
    let err = |e: std::io::Error| format!("{}: {e}", csv.display());
    let text = std::fs::read_to_string(csv).map_err(err)?;
    let mut lines: Vec<String> = text.lines().map(String::from).collect();
    if lines.len() < row + 2 {
        return Err(format!("{}: nincs {row}. képkocka", csv.display()));
    }
    let wide = lines[0].trim() == HEADER;
    lines[0] = HEADER.into();
    for (i, l) in lines.iter_mut().enumerate().skip(1) {
        if !wide && l.splitn(3, ',').count() < 3 {
            l.push(',');
        }
        if i == row + 1 {
            let mut tags = of_line(l);
            tags.retain(|t| t != tag);
            if add {
                tags.push(tag.into());
            }
            let base: Vec<&str> = l.splitn(3, ',').take(2).collect();
            *l = format!("{},{},{}", base[0], base.get(1).unwrap_or(&""), tags.join(";"));
        }
    }
    let tmp = csv.with_extension("csv.tmp");
    let mut out = lines.join("\n");
    out.push('\n');
    std::fs::write(&tmp, out).map_err(err)?;
    std::fs::rename(&tmp, csv).map_err(err)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clean_and_complete() {
        assert_eq!(clean("  jobb  kéz, ; \"emel\" "), "jobb kéz emel");
        let known: Vec<String> = ["Pihenés", "Jobb kéz emel", "Bal kéz emel"].map(String::from).into();
        assert_eq!(complete(&known, "jo"), Some("Jobb kéz emel"));
        assert_eq!(complete(&known, "kéz"), Some("Jobb kéz emel"));
        assert_eq!(complete(&known, "pihenés"), None);
        assert_eq!(complete(&known, "x"), None);
    }

    #[test]
    fn edit_old_and_new_csv() {
        let dir = std::env::temp_dir().join(format!("vid_tags_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let csv = dir.join("t.csv");
        // An old CSV without the tags column.
        std::fs::write(&csv, "timestamp,frameID\n10,1\n20,2\n30,3\n").unwrap();
        edit(&csv, 1, "a", true).unwrap();
        edit(&csv, 1, "b c", true).unwrap();
        edit(&csv, 2, "a", true).unwrap();
        assert_eq!(std::fs::read_to_string(&csv).unwrap(), "timestamp,frameID,tags\n10,1,\n20,2,a;b c\n30,3,a\n");
        edit(&csv, 1, "a", false).unwrap();
        assert_eq!(read(&csv), vec![(1, vec!["b c".to_string()]), (2, vec!["a".to_string()])]);
        assert!(edit(&csv, 3, "a", true).is_err());
        std::fs::remove_file(&csv).unwrap();
        std::fs::remove_dir(&dir).unwrap();
    }
}
