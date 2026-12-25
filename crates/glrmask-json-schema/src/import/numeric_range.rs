//! Numeric range regex generators for JSON schema constraints.
//!
//! Numeric-range parsing adapted from llguidance's JSON number parser.
//! Produces regex strings matching integers or floats within specified ranges.

type Result<T> = std::result::Result<T, String>;

fn mk_or(parts: Vec<String>) -> String {
    if parts.len() == 1 {
        parts[0].clone()
    } else {
        format!("({})", parts.join("|"))
    }
}

fn mk_or_opt(parts: Vec<String>) -> Option<String> {
    (!parts.is_empty()).then(|| mk_or(parts))
}

fn push_optional_part(parts: &mut Vec<String>, part: Option<String>) {
    if let Some(part) = part {
        parts.push(part);
    }
}

fn negative_regex(pattern: String) -> String {
    format!("-{pattern}")
}

fn num_digits(n: i64) -> usize {
    n.abs().to_string().len()
}

// Integer range.

pub fn rx_int_range(left: Option<i64>, right: Option<i64>) -> Result<String> {
    match (left, right) {
        (None, None) => Ok("-?(0|[1-9][0-9]*)".to_string()),
        (Some(left), None) => {
            if left < 0 {
                Ok(mk_or(vec![
                    rx_int_range(Some(left), Some(-1))?,
                    rx_int_range(Some(0), None)?,
                ]))
            } else {
                let max_value: i64 = "9"
                    .repeat(num_digits(left))
                    .parse()
                    .map_err(|e| format!("Failed to parse max value for left {}: {}", left, e))?;
                Ok(mk_or(vec![
                    rx_int_range(Some(left), Some(max_value))?,
                    format!("[1-9][0-9]{{{},}}", num_digits(left)),
                ]))
            }
        }
        (None, Some(right)) => {
            if right >= 0 {
                Ok(mk_or(vec![
                    rx_int_range(Some(0), Some(right))?,
                    rx_int_range(None, Some(-1))?,
                ]))
            } else {
                Ok(format!("-{}", rx_int_range(Some(-right), None)?))
            }
        }
        (Some(left), Some(right)) => {
            if left > right {
                return Err(format!(
                    "Invalid range: left ({}) > right ({})",
                    left,
                    right
                ));
            }
            if left < 0 {
                if right < 0 {
                    Ok(format!("(-{})", rx_int_range(Some(-right), Some(-left))?))
                } else {
                    Ok(format!(
                        "(-{}|{})",
                        rx_int_range(Some(0), Some(-left))?,
                        rx_int_range(Some(0), Some(right))?
                    ))
                }
            } else if num_digits(left) == num_digits(right) {
                let l = left.to_string();
                let r = right.to_string();
                if left == right {
                    return Ok(format!("({l})"));
                }

                let lpref = &l[..l.len() - 1];
                let lx = &l[l.len() - 1..];
                let rpref = &r[..r.len() - 1];
                let rx = &r[r.len() - 1..];

                if lpref == rpref {
                    return Ok(format!("({lpref}[{lx}-{rx}])"));
                }

                let mut left_rec = lpref.parse::<i64>().unwrap_or(0);
                let mut right_rec = rpref.parse::<i64>().unwrap_or(0);

                let mut parts = Vec::new();

                if lx != "0" {
                    left_rec += 1;
                    parts.push(format!("{lpref}[{lx}-9]"));
                }

                if rx != "9" {
                    right_rec -= 1;
                    parts.push(format!("{rpref}[0-{rx}]"));
                }

                if left_rec <= right_rec {
                    let inner = rx_int_range(Some(left_rec), Some(right_rec))?;
                    parts.push(format!("{inner}[0-9]"));
                }

                Ok(mk_or(parts))
            } else {
                let break_point = 10_i64
                    .checked_pow(num_digits(left) as u32)
                    .ok_or_else(|| "Overflow when calculating break point".to_string())?
                    - 1;
                Ok(mk_or(vec![
                    rx_int_range(Some(left), Some(break_point))?,
                    rx_int_range(Some(break_point + 1), Some(right))?,
                ]))
            }
        }
    }
}

// Float range helpers.

fn lexi_x_to_9(x: &str, incl: bool) -> Result<String> {
    if incl {
        if x.is_empty() {
            Ok("[0-9]*".to_string())
        } else if x.len() == 1 {
            Ok(format!("[{x}-9][0-9]*"))
        } else {
            let x0 = x.chars().next().unwrap().to_digit(10).unwrap();
            let x_rest = &x[1..];
            let mut parts = vec![format!(
                "{}{}",
                x.chars().next().unwrap(),
                lexi_x_to_9(x_rest, incl)?
            )];
            if x0 < 9 {
                parts.push(format!("[{}-9][0-9]*", x0 + 1));
            }
            Ok(mk_or(parts))
        }
    } else if x.is_empty() {
        Ok("[0-9]*[1-9]".to_string())
    } else {
        let x0 = x.chars().next().unwrap().to_digit(10).unwrap();
        let x_rest = &x[1..];
        let mut parts = vec![format!(
            "{}{}",
            x.chars().next().unwrap(),
            lexi_x_to_9(x_rest, incl)?
        )];
        if x0 < 9 {
            parts.push(format!("[{}-9][0-9]*", x0 + 1));
        }
        Ok(mk_or(parts))
    }
}

fn lexi_0_to_x(x: &str, incl: bool) -> Result<String> {
    if x.is_empty() {
        if incl {
            Ok("".to_string())
        } else {
            Err("Inclusive flag must be true for an empty string".to_string())
        }
    } else {
        let x0 = x.chars().next().unwrap().to_digit(10).unwrap();
        let x_rest = &x[1..];

        if !incl && x.len() == 1 {
            if x0 == 0 {
                return Err("x0 must be greater than 0 for non-inclusive single character".to_string());
            }
            return Ok(format!("[0-{}][0-9]*", x0 - 1));
        }

        let mut parts = vec![format!("{x0}{}", shorter_or(x_rest, lexi_0_to_x(x_rest, incl)?))];
        if x0 > 0 {
            parts.push(format!("[0-{}][0-9]*", x0 - 1));
        }
        Ok(mk_or(parts))
    }
}

/// `rest` after a digit, or no more digits: a decimal that stops before the limit's last digits is below it.
fn shorter_or(limit_rest: &str, rest: String) -> String {
    if limit_rest.is_empty() { rest } else { format!("({rest})?") }
}

fn lexi_range(ld: &str, rd: &str, ld_incl: bool, rd_incl: bool) -> Result<String> {
    if ld.len() != rd.len() {
        return Err("ld and rd must have the same length".to_string());
    }
    if ld == rd {
        if ld_incl && rd_incl {
            Ok(ld.to_string())
        } else {
            Err("Empty range when ld equals rd and not both inclusive".to_string())
        }
    } else {
        let l0 = ld.chars().next().unwrap().to_digit(10).unwrap();
        let r0 = rd.chars().next().unwrap().to_digit(10).unwrap();
        if l0 == r0 {
            let ld_rest = &ld[1..];
            let rd_rest = &rd[1..];
            let rest = lexi_range(ld_rest, rd_rest, ld_incl, rd_incl)?;
            // Stopping here writes the lower limit itself when only zeros are left of it.
            let is_lower_limit = ld_incl && ld_rest.bytes().all(|digit| digit == b'0');
            Ok(if is_lower_limit { format!("{l0}({rest})?") } else { format!("{l0}{rest}") })
        } else {
            let ld_rest = ld[1..].trim_end_matches('0');
            let mut parts = vec![format!(
                "{}{}",
                ld.chars().next().unwrap(),
                lexi_x_to_9(ld_rest, ld_incl)?
            )];
            if l0 + 1 < r0 {
                parts.push(format!("[{}-{}][0-9]*", l0 + 1, r0 - 1));
            }
            let rd_rest = rd[1..].trim_end_matches('0');
            if !rd_rest.is_empty() || rd_incl {
                parts.push(format!("{r0}{}", shorter_or(rd_rest, lexi_0_to_x(rd_rest, rd_incl)?)));
            }
            Ok(mk_or(parts))
        }
    }
}

fn float_to_str(f: f64) -> String {
    format!("{f}")
}

/// Escape a float string for use in a regex (only `.` needs escaping).
fn escape_float_str(s: &str) -> String {
    s.replace('.', "\\.")
}

fn exact_float_regex(value: f64) -> String {
    format!("({})", escape_float_str(&float_to_str(value)))
}

struct NonnegativeDecimalBounds {
    left_integer: i64,
    right_integer: i64,
    left_fraction: String,
    right_fraction: String,
}

fn decimal_fraction(rendered: &str) -> String {
    rendered.split('.').nth(1).unwrap_or("").to_string()
}

fn parse_decimal_integer(rendered: &str, label: &str) -> Result<i64> {
    rendered
        .split('.')
        .next()
        .unwrap_or("")
        .parse()
        .map_err(|e| format!("Failed to parse {label} integer part: {e}"))
}

fn nonnegative_decimal_bounds(left: f64, right: f64) -> Result<NonnegativeDecimalBounds> {
    if !left.is_finite() || !right.is_finite() {
        return Err("Infinite numbers not supported".to_string());
    }

    let left_text = float_to_str(left);
    let right_text = float_to_str(right);
    if left_text == right_text {
        return Err("Unexpected equality of left and right string representations".to_string());
    }

    Ok(NonnegativeDecimalBounds {
        left_integer: parse_decimal_integer(&left_text, "left")?,
        right_integer: parse_decimal_integer(&right_text, "right")?,
        left_fraction: decimal_fraction(&left_text),
        right_fraction: decimal_fraction(&right_text),
    })
}

fn pad_decimal_fractions(left_fraction: &mut String, right_fraction: &mut String) {
    while left_fraction.len() < right_fraction.len() {
        left_fraction.push('0');
    }
    while right_fraction.len() < left_fraction.len() {
        right_fraction.push('0');
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum FloatRangeMode {
    AllowIntegers,
    FractionOnly,
}

fn same_integer_float_part(
    bounds: &mut NonnegativeDecimalBounds,
    left_inclusive: bool,
    right_inclusive: bool,
    mode: FloatRangeMode,
) -> Result<String> {
    pad_decimal_fractions(&mut bounds.left_fraction, &mut bounds.right_fraction);
    let suffix = format!(
        "\\.{}",
        lexi_range(
            &bounds.left_fraction,
            &bounds.right_fraction,
            left_inclusive,
            right_inclusive,
        )?
    );

    if mode == FloatRangeMode::AllowIntegers
        && left_inclusive
        && bounds.left_fraction.parse::<i64>().unwrap_or(0) == 0
    {
        Ok(format!("({}({suffix})?)", bounds.left_integer))
    } else {
        Ok(format!("({}{suffix})", bounds.left_integer))
    }
}

fn lower_float_part(
    bounds: &mut NonnegativeDecimalBounds,
    left_inclusive: bool,
    mode: FloatRangeMode,
) -> Result<Option<String>> {
    match mode {
        FloatRangeMode::AllowIntegers => {
            if !bounds.left_fraction.is_empty() || !left_inclusive {
                let part = format!(
                    "({}\\.{})",
                    bounds.left_integer,
                    lexi_x_to_9(&bounds.left_fraction, left_inclusive)?
                );
                bounds.left_integer += 1;
                Ok(Some(part))
            } else {
                Ok(None)
            }
        }
        FloatRangeMode::FractionOnly => {
            let part = if !bounds.left_fraction.is_empty() {
                format!(
                    "({}\\.{})",
                    bounds.left_integer,
                    lexi_x_to_9(&bounds.left_fraction, left_inclusive)?
                )
            } else {
                format!("({}\\.[0-9]+)", bounds.left_integer)
            };
            bounds.left_integer += 1;
            Ok(Some(part))
        }
    }
}

fn middle_float_part(bounds: &NonnegativeDecimalBounds, mode: FloatRangeMode) -> Result<Option<String>> {
    if bounds.right_integer <= bounds.left_integer {
        return Ok(None);
    }

    let inner = rx_int_range(Some(bounds.left_integer), Some(bounds.right_integer - 1))?;
    Ok(Some(match mode {
        FloatRangeMode::AllowIntegers => format!("({inner}(\\.[0-9]+)?)"),
        FloatRangeMode::FractionOnly => format!("({inner}\\.[0-9]+)"),
    }))
}

fn upper_float_part(
    bounds: &NonnegativeDecimalBounds,
    right_inclusive: bool,
    mode: FloatRangeMode,
) -> Result<Option<String>> {
    if !bounds.right_fraction.is_empty() {
        let right_fraction = lexi_0_to_x(&bounds.right_fraction, right_inclusive)?;
        if mode == FloatRangeMode::FractionOnly && right_fraction.is_empty() {
            return Ok(None);
        }

        return Ok(Some(match mode {
            FloatRangeMode::AllowIntegers => {
                format!("({}(\\.{})?)", bounds.right_integer, right_fraction)
            }
            FloatRangeMode::FractionOnly => {
                format!("({}\\.{})", bounds.right_integer, right_fraction)
            }
        }));
    }

    if !right_inclusive {
        return Ok(None);
    }

    Ok(Some(match mode {
        FloatRangeMode::AllowIntegers => format!("{}(\\.0+)?", bounds.right_integer),
        FloatRangeMode::FractionOnly => format!("{}\\.0+", bounds.right_integer),
    }))
}

fn collect_nonnegative_float_parts(
    bounds: &mut NonnegativeDecimalBounds,
    left_inclusive: bool,
    right_inclusive: bool,
    mode: FloatRangeMode,
) -> Result<Vec<String>> {
    let mut parts = Vec::new();
    push_optional_part(&mut parts, lower_float_part(bounds, left_inclusive, mode)?);
    push_optional_part(&mut parts, middle_float_part(bounds, mode)?);
    push_optional_part(&mut parts, upper_float_part(bounds, right_inclusive, mode)?);
    Ok(parts)
}

// Float range.

pub fn rx_float_range(
    left: Option<f64>,
    right: Option<f64>,
    left_inclusive: bool,
    right_inclusive: bool,
) -> Result<String> {
    match (left, right) {
        (None, None) => Ok("-?(0|[1-9][0-9]*)(\\.[0-9]+)?".to_string()),
        (Some(left), None) => {
            if left < 0.0 {
                Ok(mk_or(vec![
                    rx_float_range(Some(left), Some(0.0), left_inclusive, false)?,
                    rx_float_range(Some(0.0), None, true, false)?,
                ]))
            } else {
                let left_int_part = left as i64;
                Ok(mk_or(vec![
                    rx_float_range(
                        Some(left),
                        Some(10f64.powi(num_digits(left_int_part) as i32)),
                        left_inclusive,
                        false,
                    )?,
                    format!("[1-9][0-9]{{{},}}(\\.[0-9]+)?", num_digits(left_int_part)),
                ]))
            }
        }
        (None, Some(right)) => {
            if right == 0.0 {
                let r = negative_regex(rx_float_range(Some(0.0), None, false, false)?);
                if right_inclusive {
                    Ok(mk_or(vec![r, "0".to_string()]))
                } else {
                    Ok(r)
                }
            } else if right > 0.0 {
                Ok(mk_or(vec![
                    negative_regex(rx_float_range(Some(0.0), None, false, false)?),
                    rx_float_range(Some(0.0), Some(right), true, right_inclusive)?,
                ]))
            } else {
                Ok(negative_regex(rx_float_range(
                    Some(-right),
                    None,
                    right_inclusive,
                    false,
                )?))
            }
        }
        (Some(left), Some(right)) => {
            if left > right {
                return Err(format!(
                    "Invalid range: left ({}) > right ({})",
                    left,
                    right
                ));
            }
            if left == right {
                if left_inclusive && right_inclusive {
                    Ok(exact_float_regex(left))
                } else {
                    Err("Empty range when left equals right and not both inclusive".to_string())
                }
            } else if left < 0.0 {
                if right < 0.0 {
                    Ok(format!(
                        "(-{})",
                        rx_float_range(Some(-right), Some(-left), right_inclusive, left_inclusive)?
                    ))
                } else {
                    let mut parts = vec![];
                    // Below 1 there is no whole part, and `-0` is written like any other zero.
                    let zero = left > -1.0 && (right > 0.0 || right_inclusive);
                    let neg_part =
                        rx_float_range(Some(0.0), Some(-left), zero, left_inclusive)?;
                    parts.push(format!("(-{neg_part})"));

                    if right > 0.0 || right_inclusive {
                        let pos_part =
                            rx_float_range(Some(0.0), Some(right), true, right_inclusive)?;
                        parts.push(pos_part);
                    }
                    Ok(mk_or(parts))
                }
            } else {
                nonneg_float_range(left, right, left_inclusive, right_inclusive)
            }
        }
    }
}

pub fn rx_noninteger_float_range(
    left: Option<f64>,
    right: Option<f64>,
    left_inclusive: bool,
    right_inclusive: bool,
) -> Result<Option<String>> {
    match (left, right) {
        (None, None) => Ok(Some("-?(0|[1-9][0-9]*)\\.[0-9]+".to_string())),
        (Some(left), None) => {
            if left < 0.0 {
                let mut parts = Vec::new();
                if let Some(part) = rx_noninteger_float_range(Some(left), Some(0.0), left_inclusive, false)? {
                    parts.push(part);
                }
                if let Some(part) = rx_noninteger_float_range(Some(0.0), None, true, false)? {
                    parts.push(part);
                }
                Ok(mk_or_opt(parts))
            } else {
                let left_int_part = left as i64;
                let mut parts = Vec::new();
                if let Some(part) = rx_noninteger_float_range(
                    Some(left),
                    Some(10f64.powi(num_digits(left_int_part) as i32)),
                    left_inclusive,
                    false,
                )? {
                    parts.push(part);
                }
                parts.push(format!("[1-9][0-9]{{{},}}\\.[0-9]+", num_digits(left_int_part)));
                Ok(Some(mk_or(parts)))
            }
        }
        (None, Some(right)) => {
            if right == 0.0 {
                let mut parts = Vec::new();
                push_optional_part(
                    &mut parts,
                    rx_noninteger_float_range(Some(0.0), None, false, false)?
                        .map(negative_regex),
                );
                if right_inclusive {
                    parts.push("0\\.0+".to_string());
                }
                Ok(mk_or_opt(parts))
            } else if right > 0.0 {
                let mut parts = Vec::new();
                push_optional_part(
                    &mut parts,
                    rx_noninteger_float_range(Some(0.0), None, false, false)?
                        .map(negative_regex),
                );
                push_optional_part(
                    &mut parts,
                    rx_noninteger_float_range(Some(0.0), Some(right), true, right_inclusive)?,
                );
                Ok(mk_or_opt(parts))
            } else {
                Ok(rx_noninteger_float_range(Some(-right), None, right_inclusive, false)?
                    .map(negative_regex))
            }
        }
        (Some(left), Some(right)) => {
            if left > right {
                return Err(format!(
                    "Invalid range: left ({}) > right ({})",
                    left,
                    right
                ));
            }
            if left == right {
                if !left_inclusive || !right_inclusive {
                    return Ok(None);
                }

                let rendered = float_to_str(left);
                if rendered.contains('.') {
                    Ok(Some(exact_float_regex(left)))
                } else {
                    Ok(None)
                }
            } else if left < 0.0 {
                if right < 0.0 {
                    Ok(rx_noninteger_float_range(Some(-right), Some(-left), right_inclusive, left_inclusive)?
                        .map(|part| format!("(-{part})")))
                } else {
                    let mut parts = Vec::new();
                    if let Some(part) =
                        rx_noninteger_float_range(Some(0.0), Some(-left), false, left_inclusive)?
                    {
                        parts.push(format!("(-{part})"));
                    }

                    if (right > 0.0 || right_inclusive)
                        && let Some(part) =
                            rx_noninteger_float_range(Some(0.0), Some(right), true, right_inclusive)?
                        {
                            parts.push(part);
                        }
                    Ok(mk_or_opt(parts))
                }
            } else {
                nonneg_float_range_no_ints(left, right, left_inclusive, right_inclusive)
            }
        }
    }
}

fn nonneg_float_range(
    left: f64,
    right: f64,
    left_inclusive: bool,
    right_inclusive: bool,
) -> Result<String> {
    let mut bounds = nonnegative_decimal_bounds(left, right)?;

    if bounds.left_integer == bounds.right_integer {
        same_integer_float_part(
            &mut bounds,
            left_inclusive,
            right_inclusive,
            FloatRangeMode::AllowIntegers,
        )
    } else {
        Ok(mk_or(collect_nonnegative_float_parts(
            &mut bounds,
            left_inclusive,
            right_inclusive,
            FloatRangeMode::AllowIntegers,
        )?))
    }
}

fn nonneg_float_range_no_ints(
    left: f64,
    right: f64,
    left_inclusive: bool,
    right_inclusive: bool,
) -> Result<Option<String>> {
    let mut bounds = nonnegative_decimal_bounds(left, right)?;

    if bounds.left_integer == bounds.right_integer {
        return same_integer_float_part(
            &mut bounds,
            left_inclusive,
            right_inclusive,
            FloatRangeMode::FractionOnly,
        )
        .map(Some);
    }

    Ok(mk_or_opt(collect_nonnegative_float_parts(
        &mut bounds,
        left_inclusive,
        right_inclusive,
        FloatRangeMode::FractionOnly,
    )?))
}


#[cfg(test)]
mod tests {
    use super::*;

    /// Every pair of limits in hundredths from -1.5 to 1.5, on every number with up to three decimals there.
    #[test]
    fn float_ranges_contain_the_shortest_spelling_of_every_number() {
        let shortest = |thousandths: i32| {
            let text = format!("{:.3}", f64::from(thousandths.abs()) / 1000.0);
            let sign = if thousandths < 0 { "-" } else { "" };
            format!("{sign}{}", text.trim_end_matches('0').trim_end_matches('.'))
        };
        let numbers = (-1600..=1600).map(|n| (n, shortest(n))).collect::<Vec<_>>();
        for left in (-150..=150).step_by(5) {
            for right in (left + 5..=150).step_by(15) {
                for (left_in, right_in) in [(true, true), (true, false), (false, true), (false, false)] {
                    let limits = (f64::from(left) / 100.0, f64::from(right) / 100.0);
                    let range = rx_float_range(Some(limits.0), Some(limits.1), left_in, right_in).unwrap();
                    let regex = regex::Regex::new(&format!("^(?:{range})$")).unwrap();
                    for (number, text) in &numbers {
                        let inside = (*number > left * 10 || left_in && *number == left * 10)
                            && (*number < right * 10 || right_in && *number == right * 10);
                        assert_eq!(regex.is_match(text), inside, "{text} in {limits:?} {left_in} {right_in}: {range}");
                    }
                }
            }
        }
    }
}
