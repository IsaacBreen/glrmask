//! Where a value stands in a schema document.

use std::fmt;

/// A JSON pointer that is written out only when an error needs it.
#[derive(Clone, Copy)]
pub(super) enum Place<'a> {
    Root,
    Key(&'a Place<'a>, &'a str),
    Index(&'a Place<'a>, usize),
}

impl fmt::Display for Place<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Root => f.write_str("#"),
            Self::Key(parent, key) if key.contains(['~', '/']) => {
                write!(f, "{parent}/{}", key.replace('~', "~0").replace('/', "~1"))
            }
            Self::Key(parent, key) => write!(f, "{parent}/{key}"),
            Self::Index(parent, index) => write!(f, "{parent}/{index}"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Place;

    #[test]
    fn written_as_a_pointer() {
        let list = Place::Key(&Place::Root, "anyOf");
        let item = Place::Index(&list, 12);
        assert_eq!(Place::Key(&item, "a/b~c").to_string(), "#/anyOf/12/a~1b~0c");
    }
}
