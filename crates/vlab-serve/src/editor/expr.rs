//! Arithmetic for the fields of the editor: `-(nx/2 + 0.5)*1000/fov`, `117*i*(i+1)/2`.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// A number or a formula, as the designer typed it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Expr {
    Number(f64),
    Text(String),
}

impl Default for Expr {
    fn default() -> Self {
        Expr::Number(0.0)
    }
}

impl From<f64> for Expr {
    fn from(v: f64) -> Self {
        Expr::Number(v)
    }
}

impl From<&str> for Expr {
    fn from(v: &str) -> Self {
        Expr::Text(v.into())
    }
}

/// Values of the parameters and loop counters in scope.
pub type Scope = BTreeMap<String, f64>;

/// Deep nesting would exhaust the stack of the server thread.
const MAX_DEPTH: usize = 64;
const MAX_LENGTH: usize = 2_000;

/// Names that a parameter or counter cannot take.
pub const RESERVED: [&str; 17] = [
    "pi", "gamma", "sin", "cos", "tan", "exp", "log", "sqrt", "abs", "sign", "floor", "ceil",
    "round", "min", "max", "mod", "if",
];

/// Proton gyromagnetic ratio in MHz/T, the `gamma` of the formulas.
pub const GAMMA_MHZ_PER_T: f64 = vlab_core::GAMMA_HZ_PER_T * 1e-6;

impl Expr {
    pub fn eval(&self, scope: &Scope) -> Result<f64, String> {
        let value = match self {
            Expr::Number(v) => *v,
            Expr::Text(text) => Formula::parse(text)?.eval(scope)?,
        };
        if value.is_finite() { Ok(value) } else { Err("the result is not a finite number".into()) }
    }

    pub fn formula(&self) -> Result<Formula, String> {
        match self {
            Expr::Number(v) => Ok(Formula(Node::Number(*v))),
            Expr::Text(text) => Formula::parse(text),
        }
    }
}

/// A parsed formula, for evaluation at many points.
pub struct Formula(Node);

enum Node {
    Number(f64),
    Name(String),
    Negate(Box<Node>),
    Binary(Op, Box<Node>, Box<Node>),
    Call(Function, Vec<Node>),
}

#[derive(Clone, Copy, PartialEq)]
enum Op {
    Add,
    Subtract,
    Multiply,
    Divide,
    Power,
    Less,
    LessEqual,
    Greater,
    GreaterEqual,
    Equal,
    NotEqual,
}

#[derive(Clone, Copy)]
enum Function {
    One(fn(f64) -> f64),
    Two(fn(f64, f64) -> f64),
    If,
}

fn function(name: &str) -> Option<Function> {
    use Function::{If, One, Two};
    Some(match name {
        "sin" => One(f64::sin),
        "cos" => One(f64::cos),
        "tan" => One(f64::tan),
        "exp" => One(f64::exp),
        "log" => One(f64::ln),
        "sqrt" => One(f64::sqrt),
        "abs" => One(f64::abs),
        "sign" => One(|x| if x == 0.0 { 0.0 } else { x.signum() }),
        "floor" => One(f64::floor),
        "ceil" => One(f64::ceil),
        "round" => One(f64::round),
        "min" => Two(f64::min),
        "max" => Two(f64::max),
        // Never negative, so that a phase stays within one turn.
        "mod" => Two(f64::rem_euclid),
        "if" => If,
        _ => return None,
    })
}

impl Formula {
    pub fn parse(text: &str) -> Result<Formula, String> {
        if text.len() > MAX_LENGTH {
            return Err(format!("a formula may hold {MAX_LENGTH} characters"));
        }
        let mut p = Parser { text: text.as_bytes(), at: 0, depth: 0 };
        let node = p.comparison()?;
        p.space();
        if p.at < p.text.len() {
            return Err(format!("unexpected ‘{}’", &text[floor_char(text, p.at)..]));
        }
        Ok(Formula(node))
    }

    pub fn eval(&self, scope: &Scope) -> Result<f64, String> {
        self.0.eval(&|name| scope.get(name).copied())
    }

    /// The value with one more name in scope, such as the time in a waveform.
    pub fn eval_at(&self, scope: &Scope, name: &str, value: f64) -> Result<f64, String> {
        let v = self.0.eval(&|n| if n == name { Some(value) } else { scope.get(n).copied() })?;
        if v.is_finite() {
            Ok(v)
        } else {
            Err(format!("the formula has no finite value at {name} = {value}"))
        }
    }
}

fn floor_char(text: &str, mut at: usize) -> usize {
    while !text.is_char_boundary(at) {
        at -= 1;
    }
    at
}

impl Node {
    fn eval(&self, get: &dyn Fn(&str) -> Option<f64>) -> Result<f64, String> {
        Ok(match self {
            Node::Number(v) => *v,
            Node::Name(name) => match name.as_str() {
                "pi" => std::f64::consts::PI,
                "gamma" => GAMMA_MHZ_PER_T,
                _ => get(name).ok_or_else(|| format!("unknown name ‘{name}’"))?,
            },
            Node::Negate(a) => -a.eval(get)?,
            Node::Binary(op, a, b) => {
                let (a, b) = (a.eval(get)?, b.eval(get)?);
                let truth = |t: bool| f64::from(u8::from(t));
                match op {
                    Op::Add => a + b,
                    Op::Subtract => a - b,
                    Op::Multiply => a * b,
                    Op::Divide if b == 0.0 => return Err("division by zero".into()),
                    Op::Divide => a / b,
                    Op::Power => a.powf(b),
                    Op::Less => truth(a < b),
                    Op::LessEqual => truth(a <= b),
                    Op::Greater => truth(a > b),
                    Op::GreaterEqual => truth(a >= b),
                    Op::Equal => truth(a == b),
                    Op::NotEqual => truth(a != b),
                }
            }
            Node::Call(Function::One(f), args) => f(args[0].eval(get)?),
            Node::Call(Function::Two(f), args) => f(args[0].eval(get)?, args[1].eval(get)?),
            // Only the chosen branch counts, so `if(n > 0, 1/n, 0)` works.
            Node::Call(Function::If, args) => {
                args[if args[0].eval(get)? != 0.0 { 1 } else { 2 }].eval(get)?
            }
        })
    }
}

struct Parser<'a> {
    text: &'a [u8],
    at: usize,
    depth: usize,
}

impl Parser<'_> {
    fn space(&mut self) {
        while self.text.get(self.at).is_some_and(u8::is_ascii_whitespace) {
            self.at += 1;
        }
    }

    fn take(&mut self, symbol: &str) -> bool {
        self.space();
        let found = self.text[self.at..].starts_with(symbol.as_bytes());
        if found {
            self.at += symbol.len();
        }
        found
    }

    fn deeper<T>(&mut self, f: impl FnOnce(&mut Self) -> Result<T, String>) -> Result<T, String> {
        self.depth += 1;
        if self.depth > MAX_DEPTH {
            return Err("too many nested brackets or signs".into());
        }
        let out = f(self);
        self.depth -= 1;
        out
    }

    fn comparison(&mut self) -> Result<Node, String> {
        let left = self.sum()?;
        for (symbol, op) in [
            ("<=", Op::LessEqual),
            (">=", Op::GreaterEqual),
            ("==", Op::Equal),
            ("!=", Op::NotEqual),
            ("<", Op::Less),
            (">", Op::Greater),
        ] {
            if self.take(symbol) {
                return Ok(Node::Binary(op, Box::new(left), Box::new(self.sum()?)));
            }
        }
        Ok(left)
    }

    fn sum(&mut self) -> Result<Node, String> {
        let mut left = self.product()?;
        loop {
            let op = if self.take("+") {
                Op::Add
            } else if self.take("-") {
                Op::Subtract
            } else {
                return Ok(left);
            };
            left = Node::Binary(op, Box::new(left), Box::new(self.product()?));
        }
    }

    fn product(&mut self) -> Result<Node, String> {
        let mut left = self.sign()?;
        loop {
            let op = if self.take("*") {
                Op::Multiply
            } else if self.take("/") {
                Op::Divide
            } else {
                return Ok(left);
            };
            left = Node::Binary(op, Box::new(left), Box::new(self.sign()?));
        }
    }

    /// A sign binds less tightly than a power: `-2^2` is -4.
    fn sign(&mut self) -> Result<Node, String> {
        if self.take("-") {
            return self.deeper(|p| Ok(Node::Negate(Box::new(p.sign()?))));
        }
        if self.take("+") {
            return self.deeper(Self::sign);
        }
        let base = self.atom()?;
        if self.take("^") {
            let power = self.deeper(Self::sign)?;
            return Ok(Node::Binary(Op::Power, Box::new(base), Box::new(power)));
        }
        Ok(base)
    }

    fn atom(&mut self) -> Result<Node, String> {
        if self.take("(") {
            let inner = self.deeper(Self::comparison)?;
            return if self.take(")") { Ok(inner) } else { Err("a bracket is not closed".into()) };
        }
        let start = self.at;
        let next = |p: &Self| p.text.get(p.at).copied().unwrap_or(0);
        if next(self).is_ascii_digit() || next(self) == b'.' {
            while next(self).is_ascii_digit() || next(self) == b'.' {
                self.at += 1;
            }
            // An exponent only counts with digits behind it.
            if matches!(next(self), b'e' | b'E') {
                let sign = usize::from(matches!(self.text.get(self.at + 1), Some(b'+' | b'-')));
                if self.text.get(self.at + 1 + sign).is_some_and(u8::is_ascii_digit) {
                    self.at += 1 + sign;
                    while next(self).is_ascii_digit() {
                        self.at += 1;
                    }
                }
            }
            let text = String::from_utf8_lossy(&self.text[start..self.at]);
            return text.parse().map(Node::Number).map_err(|_| format!("‘{text}’ is no number"));
        }
        if !(next(self).is_ascii_alphabetic() || next(self) == b'_') {
            return Err(if start >= self.text.len() {
                "the formula is not complete".into()
            } else {
                let rest = String::from_utf8_lossy(&self.text[start..]);
                format!("unexpected ‘{}’", rest.chars().next().unwrap_or(' '))
            });
        }
        while next(self).is_ascii_alphanumeric() || next(self) == b'_' {
            self.at += 1;
        }
        let name = String::from_utf8_lossy(&self.text[start..self.at]).into_owned();
        let Some(f) = function(&name) else { return Ok(Node::Name(name)) };
        if !self.take("(") {
            return Err(format!("{name} needs brackets"));
        }
        let args = self.deeper(|p| {
            let mut args = vec![p.comparison()?];
            while p.take(",") {
                args.push(p.comparison()?);
            }
            Ok(args)
        })?;
        if !self.take(")") {
            return Err("a bracket is not closed".into());
        }
        let wanted = match f {
            Function::One(_) => 1,
            Function::Two(_) => 2,
            Function::If => 3,
        };
        if args.len() != wanted {
            return Err(format!("{name} takes {wanted} value(s), not {}", args.len()));
        }
        Ok(Node::Call(f, args))
    }
}

/// Whether a parameter or counter may have this name.
pub fn valid_name(name: &str) -> Result<(), String> {
    let mut letters = name.chars();
    let good = letters.next().is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
        && letters.all(|c| c.is_ascii_alphanumeric() || c == '_');
    if !good {
        return Err(format!("‘{name}’ is no valid name: use letters, digits and _"));
    }
    if RESERVED.contains(&name) {
        return Err(format!("‘{name}’ already has a meaning in formulas"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn value(text: &str) -> Result<f64, String> {
        let scope = Scope::from([("i".into(), 3.0), ("fov".into(), 220.0)]);
        Expr::from(text).eval(&scope)
    }

    #[test]
    fn formulas_follow_the_usual_order_of_operations() {
        for (text, expected) in [
            ("1 + 2*3", 7.0),
            ("-2^2", -4.0),
            ("2^-1", 0.5),
            ("2^3^2", 512.0),
            ("10 - 4 - 3", 3.0),
            ("16/4/2", 2.0),
            ("mod(117*i*(i+1)/2, 360)", 342.0),
            ("mod(-90, 360)", 270.0),
            ("if(i > 2, 5, 1/0)", 5.0),
            ("min(i, 2) + max(i, 2)", 5.0),
            ("1.5e3", 1500.0),
            ("(i == 3) + (i != 3)", 1.0),
            ("1000/fov*2.2", 10.0),
        ] {
            let got = value(text).unwrap_or_else(|e| panic!("{text}: {e}"));
            assert!((got - expected).abs() < 1e-12, "{text} gave {got}");
        }
    }

    #[test]
    fn faulty_formulas_give_an_error_and_never_a_panic() {
        for text in [
            "", "1 +", "(1", "1)", "sin", "sin()", "min(1)", "1..2", "nope", "1/0", "sqrt(-1)",
            "é", "2 é", "if(1,2)", "1 2", "log(0)",
        ] {
            assert!(value(text).is_err(), "{text:?} was accepted");
        }
        assert!(value(&"(".repeat(5000)).is_err());
        assert!(value(&"-".repeat(1500)).is_err());
        assert!(value(&"2^".repeat(900)).is_err());
        assert!(valid_name("te_1").is_ok());
        assert!(
            valid_name("1te").is_err() && valid_name("max").is_err() && valid_name("").is_err()
        );
    }
}
