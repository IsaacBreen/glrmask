//! The `format` names GLRMask enforces, each as one regular language.
//! Every match is plain ASCII without `"` or `\`, so the decoded string and its JSON body are the same text.

macro_rules! date {
    () => {
        concat!(
            r"(?:[0-9]{4}-(?:",
            r"(?:0[13578]|1[02])-(?:0[1-9]|[12][0-9]|3[01])",
            r"|(?:0[469]|11)-(?:0[1-9]|[12][0-9]|30)",
            r"|02-(?:0[1-9]|1[0-9]|2[0-8]))",
            // 29 February in leap years.
            r"|(?:[0-9]{2}(?:0[48]|[2468][048]|[13579][26])|(?:[02468][048]|[13579][26])00)-02-29)",
        )
    };
}

// RFC 3339 allows second 60 only for real leap seconds, which no regex knows. It's refused.
macro_rules! time {
    () => {
        r"(?:[01][0-9]|2[0-3]):[0-5][0-9]:[0-5][0-9](?:\.[0-9]+)?(?:[Zz]|[+-](?:[01][0-9]|2[0-3]):[0-5][0-9])"
    };
}

macro_rules! duration_time {
    () => {
        r"T(?:[0-9]+H(?:[0-9]+M(?:[0-9]+S)?)?|[0-9]+M(?:[0-9]+S)?|[0-9]+S)"
    };
}

macro_rules! octet {
    () => {
        r"(?:25[0-5]|2[0-4][0-9]|1[0-9]{2}|[1-9]?[0-9])"
    };
}

macro_rules! ipv4 {
    () => {
        concat!(octet!(), r"(?:\.", octet!(), r"){3}")
    };
}

// The last 32 bits of an IPv6 address.
macro_rules! ls32 {
    () => {
        concat!(r"(?:[0-9A-Fa-f]{1,4}:[0-9A-Fa-f]{1,4}|", ipv4!(), r")")
    };
}

// RFC 3986, section 3.2.2.
macro_rules! ipv6 {
    () => {
        concat!(
            r"(?:(?:[0-9A-Fa-f]{1,4}:){6}", ls32!(),
            r"|::(?:[0-9A-Fa-f]{1,4}:){0,5}", ls32!(),
            r"|[0-9A-Fa-f]{1,4}::(?:[0-9A-Fa-f]{1,4}:){0,4}", ls32!(),
            r"|(?:[0-9A-Fa-f]{1,4}:){1,2}:(?:[0-9A-Fa-f]{1,4}:){0,3}", ls32!(),
            r"|(?:[0-9A-Fa-f]{1,4}:){1,3}:(?:[0-9A-Fa-f]{1,4}:){0,2}", ls32!(),
            r"|(?:[0-9A-Fa-f]{1,4}:){1,4}:(?:[0-9A-Fa-f]{1,4}:){0,1}", ls32!(),
            r"|(?:[0-9A-Fa-f]{1,4}:){1,5}:", ls32!(),
            r"|(?:[0-9A-Fa-f]{1,4}:){1,6}:[0-9A-Fa-f]{1,4}",
            r"|(?:[0-9A-Fa-f]{1,4}:){1,7}:",
            r"|::[0-9A-Fa-f]{1,4}|::)",
        )
    };
}

macro_rules! atom {
    () => {
        r"[A-Za-z0-9!#$%&'*+/=?^_`{|}~-]+"
    };
}

macro_rules! domain_label {
    () => {
        r"[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?"
    };
}

macro_rules! host_label {
    () => {
        r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?"
    };
}

macro_rules! uri_segment {
    () => {
        r"(?:[A-Za-z0-9._~:@!$&'()*+,;=-]|%[0-9A-Fa-f]{2})"
    };
}

macro_rules! uri_query {
    () => {
        r"(?:[A-Za-z0-9._~:/?@!$&'()*+,;=-]|%[0-9A-Fa-f]{2})*"
    };
}

// RFC 3986, appendix A. The branches are the four forms of `hier-part`.
macro_rules! uri {
    () => {
        concat!(
            r"[A-Za-z][A-Za-z0-9+.-]*:",
            r"(?://(?:(?:[A-Za-z0-9._~!$&'()*+,;=:-]|%[0-9A-Fa-f]{2})*@)?",
            r"(?:\[(?:", ipv6!(), r"|[Vv][0-9A-Fa-f]+\.[A-Za-z0-9._~!$&'()*+,;=:-]+)\]",
            r"|(?:[A-Za-z0-9._~!$&'()*+,;=-]|%[0-9A-Fa-f]{2})*)",
            r"(?::[0-9]*)?(?:/", uri_segment!(), r"*)*",
            r"|/(?:", uri_segment!(), r"+(?:/", uri_segment!(), r"*)*)?",
            r"|", uri_segment!(), r"+(?:/", uri_segment!(), r"*)*)?",
            r"(?:\?", uri_query!(), r")?(?:#", uri_query!(), r")?",
        )
    };
}

/// Every format that `body_regex` knows, for the error about another one.
pub(super) const SUPPORTED: &str = "date-time, date, time, duration, email, hostname, ipv4, ipv6, uuid, uri";

/// The regex for the whole string under `format`, or `None` if GLRMask doesn't know the name.
pub(super) fn body_regex(format: &str) -> Option<&'static str> {
    Some(match format {
        "date-time" => concat!(date!(), "[Tt]", time!()),
        "date" => date!(),
        "time" => time!(),
        // RFC 3339, appendix A.
        "duration" => concat!(
            r"P(?:(?:[0-9]+Y(?:[0-9]+M(?:[0-9]+D)?)?|[0-9]+M(?:[0-9]+D)?|[0-9]+D)(?:", duration_time!(), r")?",
            r"|", duration_time!(), r"|[0-9]+W)",
        ),
        // RFC 5321 mailboxes, without quoted local parts and IPv6 domains.
        "email" => concat!(
            atom!(), r"(?:\.", atom!(), r")*@(?:",
            domain_label!(), r"(?:\.", domain_label!(), r")*|\[", ipv4!(), r"\])",
        ),
        "hostname" => concat!(host_label!(), r"(?:\.", host_label!(), r")*"),
        "ipv4" => ipv4!(),
        "ipv6" => ipv6!(),
        "uuid" => r"[0-9A-Fa-f]{8}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{12}",
        "uri" => uri!(),
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::{SUPPORTED, body_regex};
    use regex::Regex;

    // Mostly from the official JSON Schema test suite.
    const CASES: &[(&str, &[&str], &[&str])] = &[
        ("date-time",
            &["1963-06-19T08:30:06.283185Z", "1990-12-31T15:59:50.123-08:00", "2020-02-29t00:00:00z"],
            &["2021-02-29T00:00:00Z", "1990-02-31T15:59:59.123-08:00", "1998-12-31T23:58:60Z", "1963-06-19 08:30:06Z", "2013-350T01:01:01Z", "1963-06-19T08:30:06", "1990-12-31T24:00:00Z"]),
        ("date",
            &["1963-06-19", "2000-02-29", "2020-02-29", "2024-12-31", "0000-02-29"],
            &["1900-02-29", "2021-02-29", "2021-02-30", "2020-04-31", "2020-13-01", "2020-00-01", "2020-01-00", "98-01-01", "2013-350", "06/19/1963", "2023-W01-1"]),
        ("time",
            &["08:30:06Z", "00:00:00.52Z", "23:59:59+01:30", "08:30:06z"],
            &["08:30:06", "24:00:00Z", "00:60:00Z", "23:59:60Z", "008:030:006Z", "08:30:06-8:00", "01:02:03+24:00", "08:30:06.Z"]),
        ("duration",
            &["P4DT12H30M5S", "P4Y", "PT0S", "P0D", "P1M", "PT1M", "PT36H", "P2W", "P1Y2M3DT4H5M6S"],
            &["PT1D", "P", "P1YT", "PT", "P2D1Y", "P2S", "P1Y2W", "P1", "4DT12H30M5S", "P1Y1D"]),
        ("email",
            &["joe.bloggs@example.com", "te~st@example.com", "~test@example.com", "a@b", "joe@[127.0.0.1]"],
            &["2962", ".test@example.com", "test.@example.com", "te..st@example.com", "joe@", "joe@-example.com", "joe@[127.0.0.300]", "joe bloggs@example.com"]),
        ("hostname",
            &["www.example.com", "1host", "a", "xn--4gbwdl.xn--wgbh1c"],
            &["-a", "a-", "not_a_valid_host_name", "a..b", "a.", ".", "", "abcdefghijklmnopqrstuvwxyzabcdefghijklmnopqrstuvwxyzabcdefghijkl.com"]),
        ("ipv4",
            &["192.168.0.1", "0.0.0.0", "255.255.255.255"],
            &["127.0.0.0.1", "256.256.256.256", "127.0", "0x7f000001", "087.10.0.1", "1.2.3.4/24"]),
        ("ipv6",
            &["::1", "::", "::abef", "1::", "d6::", "1:d6::42", "::ffff:192.168.0.1", "1:2:3:4:5:6:7:8", "1::2:192.168.0.1", "1:2:3:4:5:6:7::"],
            &["12345::", ":2:3:4:5:6:7:8", "1:2:3:4:5:6:7:", "1::d6::42", "1:2:3:4:5:6:7:8:9", "1:2:3:4:1.2.3", "::ffff:256.1.1.1", ":", "1", "fe80::a%eth1", "::laptop"]),
        ("uuid",
            &["2EB8AA08-aa98-11ea-B4AA-73B441D16380", "00000000-0000-0000-0000-000000000000"],
            &["2eb8aa08-aa98-11ea-b4aa-73b441d1638", "2eb8aa08aa9811eab4aa73b441d16380", "2eb8aa08-aa98-11ea-b4ga-73b441d16380"]),
        ("uri",
            &["http://foo.bar/?baz=qux#quux", "http://foo.bar/?q=Test%20URL-encoded%20stuff", "http://-.~_!$&'()*+,;=:%40:80%2f::::::@example.com", "http://223.255.255.254", "ftp://ftp.is.co.za/rfc/rfc1808.txt", "ldap://[2001:db8::7]/c=GB?objectClass?one", "mailto:John.Doe@example.com", "tel:+1-816-555-1212", "urn:oasis:names:specification:docbook:dtd:xml:4.1.2", "file:/etc/hosts", "file:///etc/hosts", "http://[v7.a]/", "a:"],
            &["//foo.bar/?baz=qux#quux", "/abc", "\\\\WINDOWS\\fileshare", "abc", "http:// shouldfail.com", ":// should fail", "bar,baz:foo", "https://[@example.org/test.txt", "https://example.org/foobar\\.txt", "https://example.org/foobar<>.txt", "https://##", "https://%!", "http://[1::2::3]/"]),
    ];

    #[test]
    fn formats_follow_their_specifications() {
        for (format, valid, invalid) in CASES {
            let regex = Regex::new(&format!("^(?:{})$", body_regex(format).unwrap())).unwrap();
            for text in *valid {
                assert!(regex.is_match(text), "{format} should take {text:?}");
            }
            for text in *invalid {
                assert!(!regex.is_match(text), "{format} should refuse {text:?}");
            }
        }
    }

    #[test]
    fn supported_lists_every_format() {
        let mut listed: Vec<_> = SUPPORTED.split(", ").collect();
        assert!(listed.iter().all(|format| body_regex(format).is_some()));
        let mut tested: Vec<_> = CASES.iter().map(|case| case.0).collect();
        listed.sort_unstable();
        tested.sort_unstable();
        assert_eq!(listed, tested);
    }

    #[test]
    fn unknown_names_have_no_regex() {
        for format in ["", "Date", "color", "int32", "uri-reference"] {
            assert_eq!(body_regex(format), None);
        }
    }
}
