//! Structured control flow: blocks, loops, switches, calls and returns.

use super::numbers::op;
use super::{Kind, MAX_BLOCKS, Result, Translator, unsupported};
use crate::ir::Op;

/// The innermost loop or switch. A loop's body normally ends by falling into the
/// continue block. A continue statement needs more: the body is made another
/// loop that runs once, continuing is breaking out of that one, and `broke` says
/// that the real loop is to be left too. `retry` asks for that. A switch is a
/// loop that runs once; `continued` remembers that it was left in order to
/// continue.
#[derive(Clone, Copy, Default)]
pub(super) struct Breakable {
    broke: Option<u32>,
    wrapped: bool,
    retry: bool,
    continued: Option<u32>,
    header: u32,
    continue_target: u32,
}

/// The function being translated: where its result goes; if it returns from more
/// places than its end, it is wrapped in a loop that runs once and returning is
/// breaking out of it.
#[derive(Clone, Default)]
pub(super) struct Frame {
    result: Vec<u32>,
    wrapped: bool,
    /// Set when returning also means leaving the loops in between.
    returned: Option<u32>,
    loops: u32,
}

/// Where a region of blocks ends.
#[derive(Clone, Copy)]
struct Limits {
    /// The label control has to reach; 0: until return.
    stop: u32,
    break_target: u32,
    loop_header: u32,
}

const MAX_CASES: usize = 64;

impl Translator<'_> {
    fn label(&self, id: u32) -> Result<usize> {
        match self.id(id)?.kind {
            Kind::Label(at) => Ok(at),
            _ => unsupported("not a label", id),
        }
    }

    /// At the end of a block: write the incoming value of every phi it feeds.
    fn feed_phis(&mut self, label: u32) -> Result {
        for i in 0..self.phis.len() {
            let w = self.instruction_at(self.phis[i].at)?;
            for pair in w[3..].as_chunks::<2>().0 {
                if pair[1] == label {
                    let vars = self.phis[i].vars.clone();
                    for (c, var) in vars.into_iter().enumerate() {
                        let value = self.comp(pair[0], c)?;
                        self.op2(Op::Store, var, value);
                    }
                }
            }
        }
        Ok(())
    }

    /// The block at this label contains nothing but a branch to target.
    fn only_branches_to(&self, label: u32, target: u32) -> Result<bool> {
        let at = self.label(label)? + 2;
        let w = self.instruction_at(at)?;
        Ok(target != 0 && w[0] & 0xFFFF == op::BRANCH && w[1] == target)
    }

    /// Leaves the innermost loop where condition is true.
    fn break_if(&mut self, condition: u32) {
        if let Some(broke) = self.innermost.broke {
            self.op2(Op::Store, broke, condition);
        }
        self.op1(Op::BreakIf, condition);
    }

    /// Continues the enclosing loop where condition is true.
    fn continue_if(&mut self, condition: u32) {
        if let Some(continued) = self.innermost.continued {
            self.op2(Op::Store, continued, condition); // out of the switch first
            self.op1(Op::BreakIf, condition);
        } else if self.innermost.wrapped {
            self.op1(Op::BreakIf, condition);
        } else {
            self.innermost.retry = true; // translate the loop again
        }
    }

    fn leave_function(&mut self) {
        if !self.frame.wrapped {
            return; // this is its end
        }
        let ones = self.ones();
        if let (Some(returned), true) = (self.frame.returned, self.frame.loops > 0) {
            self.op2(Op::Store, returned, ones);
        }
        self.break_if(ones);
    }

    fn break_always(&mut self) {
        let ones = self.ones();
        self.break_if(ones);
    }

    /// An unconditional break of the innermost loop of the IR, whatever the
    /// SPIR-V loop is.
    fn close_once(&mut self) {
        let ones = self.ones();
        self.op1(Op::BreakIf, ones);
        self.emit(Op::Endloop, 0, 0, 0, 0);
    }

    /// The loop whose header block is `header`.
    fn loop_region(&mut self, header: u32, merge: u32, continue_target: u32) -> Result {
        let outer = self.innermost;
        let start = self.p.inst.len();
        let mut wrapped = false;
        let limits = |stop| Limits {
            stop,
            break_target: merge,
            loop_header: header,
        };

        self.frame.loops += 1;
        loop {
            self.p.inst.truncate(start);
            self.innermost = Breakable {
                broke: None,
                wrapped,
                retry: false,
                continued: None,
                header,
                continue_target: if continue_target != header {
                    continue_target
                } else {
                    0
                },
            };
            if wrapped {
                self.innermost.broke = Some(self.op1(Op::Var, self.zero));
            }
            self.emit(Op::Loop, 0, 0, 0, 0);
            if !wrapped {
                self.region(header, limits(header))?; // header .. back edge
                if self.innermost.retry {
                    wrapped = true;
                    continue;
                }
            } else {
                let broke = self.innermost.broke.expect("set above");
                self.op2(Op::Store, broke, self.zero);
                self.emit(Op::Loop, 0, 0, 0, 0);
                self.region(header, limits(continue_target))?; // the body
                self.close_once();
                self.op1(Op::BreakIf, broke);
                self.innermost.broke = None;
                self.innermost.continue_target = 0;
                self.region(continue_target, limits(header))?; // up to the back edge
            }
            break;
        }
        self.emit(Op::Endloop, 0, 0, 0, 0);
        self.frame.loops -= 1;
        self.innermost = outer;
        if let Some(returned) = self.frame.returned {
            self.break_if(returned); // returned from inside
        }
        Ok(())
    }

    /// OpSwitch: the cases in the order of their blocks, so that one can fall
    /// into the next; falling is remembered in a variable.
    fn switch_region(&mut self, w: &[u32], merge: u32) -> Result {
        let selector = self.scalar(w[1])?;
        let otherwise = w[2];
        let pairs: Vec<(u32, u32)> = w[3..]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|p| (p[0], p[1]))
            .collect();

        let mut cases = Vec::new(); // (block offset, label)
        for label in std::iter::once(otherwise).chain(pairs.iter().map(|p| p.1)) {
            if label != merge && !cases.iter().any(|&(_, l)| l == label) {
                if cases.len() == MAX_CASES {
                    return unsupported("too many cases", MAX_CASES as u32);
                }
                cases.push((self.label(label)?, label));
            }
        }
        cases.sort_unstable();

        // which cases the selector names, for the default
        let mut any = self.zero;
        for &(literal, _) in &pairs {
            let literal = self.constant(literal);
            let equal = self.op2(Op::Ieq, selector, literal);
            any = self.op2(Op::Or, any, equal);
        }

        let outer = self.innermost;
        let fell = self.op1(Op::Var, self.zero);
        let continued = self.op1(Op::Var, self.zero);
        self.op2(Op::Store, fell, self.zero);
        self.op2(Op::Store, continued, self.zero);
        self.innermost.broke = None;
        self.innermost.header = 0;
        self.innermost.continued = (outer.continue_target != 0).then_some(continued);
        self.frame.loops += 1;
        self.emit(Op::Loop, 0, 0, 0, 0);
        for n in 0..cases.len() {
            let label = cases[n].1;
            let unnamed = if label == otherwise {
                self.invert(any)
            } else {
                self.zero
            };
            let mut take = self.op2(Op::Or, fell, unnamed);
            for &(literal, target) in &pairs {
                if target == label {
                    let literal = self.constant(literal);
                    let equal = self.op2(Op::Ieq, selector, literal);
                    take = self.op2(Op::Or, take, equal);
                }
            }
            self.op1(Op::If, take);
            let ones = self.ones();
            self.op2(Op::Store, fell, ones);
            let limits = Limits {
                stop: cases.get(n + 1).map_or(merge, |c| c.1),
                break_target: merge,
                loop_header: outer.header,
            };
            self.region(label, limits)?;
            self.emit(Op::Endif, 0, 0, 0, 0);
        }
        self.close_once();
        self.frame.loops -= 1;
        self.innermost = outer;
        if let Some(returned) = self.frame.returned {
            self.break_if(returned);
        }
        if outer.continue_target != 0 {
            self.continue_if(continued);
        }
        Ok(())
    }

    /// Translates blocks from `label` until control reaches the limits.
    fn region(&mut self, label: u32, limits: Limits) -> Result {
        self.depth += 1;
        if self.depth > 64 {
            return unsupported("control flow too deep", self.depth);
        }
        let mut next = Some(label);
        while let Some(label) = next {
            next = self.block(label, limits)?;
        }
        self.depth -= 1;
        Ok(())
    }

    /// One block and the constructs it heads. Returns the block to go on with.
    fn block(&mut self, label: u32, limits: Limits) -> Result<Option<u32>> {
        let Limits {
            stop,
            break_target,
            loop_header,
        } = limits;
        self.blocks += 1;
        if self.blocks > MAX_BLOCKS {
            return unsupported("shader too complex", MAX_BLOCKS);
        }
        self.too_long()?;
        let go_on = |to: u32| Ok((to != stop).then_some(to));
        let mut at = self.label(label)? + 2;
        let mut merge = 0;
        loop {
            let w = self.instruction_at(at)?;
            let here = at;
            at += w.len();
            let opcode = w[0] & 0xFFFF;
            if matches!(opcode, op::BRANCH | op::BRANCH_CONDITIONAL | op::SWITCH) {
                self.feed_phis(label)?;
            }
            match opcode {
                op::LOOP_MERGE if label != loop_header => {
                    // the header block: translate the whole loop from here
                    self.loop_region(label, w[1], w[2])?;
                    return Ok(Some(w[1]));
                }
                op::LOOP_MERGE => {} // already inside it
                op::SELECTION_MERGE => merge = w[1],
                op::BRANCH => {
                    let target = w[1];
                    if target == stop {
                        return Ok(None);
                    }
                    if target == break_target {
                        self.break_always(); // inside an if
                        return Ok(None);
                    }
                    if target == self.innermost.continue_target && stop != self.innermost.header {
                        let ones = self.ones();
                        self.continue_if(ones); // a continue statement
                        return Ok(None);
                    }
                    return Ok(Some(target));
                }
                op::SWITCH if merge != 0 => {
                    self.switch_region(w, merge)?;
                    return go_on(merge);
                }
                op::BRANCH_CONDITIONAL => {
                    let c = self.scalar(w[1])?;
                    let (yes, no) = (w[2], w[3]);
                    if merge == 0 && no == break_target {
                        let done = self.invert(c); // loop condition
                        self.break_if(done);
                        return go_on(yes);
                    }
                    if merge == 0 {
                        return unsupported("unstructured branch", yes);
                    }
                    if no == merge && self.only_branches_to(yes, break_target)? {
                        self.break_if(c); // if (c) break;
                    } else {
                        let inner = Limits {
                            stop: merge,
                            ..limits
                        };
                        self.op1(Op::If, c);
                        if yes != merge {
                            self.region(yes, inner)?;
                        }
                        if no != merge {
                            self.emit(Op::Else, 0, 0, 0, 0);
                            self.region(no, inner)?;
                        }
                        self.emit(Op::Endif, 0, 0, 0, 0);
                    }
                    return go_on(merge);
                }
                op::RETURN | op::RETURN_VALUE => {
                    if opcode == op::RETURN_VALUE {
                        for (c, var) in self.frame.result.clone().into_iter().enumerate() {
                            let value = self.comp(w[1], c)?;
                            self.op2(Op::Store, var, value);
                        }
                    }
                    self.leave_function();
                    return Ok(None);
                }
                // the pixel is marked, and the function left as by a return:
                // nothing after it can be seen, and a loop must still end
                op::KILL => {
                    self.emit(Op::Discard, 0, 0, 0, 0);
                    self.leave_function();
                    return Ok(None);
                }
                op::UNREACHABLE => return Ok(None),
                op::FUNCTION_CALL => self.call(w)?,
                _ => {
                    self.instruction(here, w)?;
                    self.too_long()?;
                    // remember the type of a new value, to index into it later
                    let has_result = !matches!(
                        opcode,
                        op::STORE
                            | op::ATOMIC_STORE
                            | op::CONTROL_BARRIER
                            | op::MEMORY_BARRIER
                            | op::LINE
                    );
                    if has_result
                        && w.len() >= 3
                        && let Ok(id) = self.id_mut(w[2])
                        && matches!(id.kind, Kind::Value(_))
                    {
                        id.ty = w[1];
                    }
                }
            }
        }
    }

    /// Translates the body of the function whose OpFunction is at `def`, its
    /// parameters already bound.
    pub(super) fn function_body(&mut self, def: usize) -> Result {
        let mut first = None;
        let (mut returns, mut at_end) = (0, false);
        let mut at = def;
        while at < self.w.len() {
            let w = self.instruction_at(at)?;
            let opcode = w[0] & 0xFFFF;
            if opcode == op::FUNCTION_END {
                break;
            }
            if opcode == op::LABEL && first.is_none() {
                first = Some(w[1]);
            }
            let is_return = matches!(opcode, op::KILL | op::RETURN | op::RETURN_VALUE);
            if opcode != op::LINE && opcode != op::NO_LINE {
                at_end = is_return;
            }
            returns += u32::from(is_return);
            at += w.len();
        }
        let Some(first) = first else {
            return unsupported("no function", 0);
        };

        self.frame.wrapped = returns != 1 || !at_end;
        self.frame.returned = None;
        self.frame.loops = 0;
        self.innermost = Breakable::default();
        if self.frame.wrapped {
            let returned = self.op1(Op::Var, self.zero);
            self.op2(Op::Store, returned, self.zero);
            self.frame.returned = Some(returned);
            self.emit(Op::Loop, 0, 0, 0, 0);
        }
        self.region(
            first,
            Limits {
                stop: 0,
                break_target: 0,
                loop_header: 0,
            },
        )?;
        if self.frame.wrapped {
            self.close_once();
        }
        Ok(())
    }

    /// Calls are inlined.
    fn call(&mut self, w: &[u32]) -> Result {
        let def = self.id(w[3])?.def;
        let Some(def) = def.filter(|&def| self.w[def] & 0xFFFF == op::FUNCTION) else {
            return unsupported("not a function", w[3]);
        };

        let mut arguments = w[4..].iter();
        let mut at = def + (self.w[def] >> 16) as usize;
        loop {
            let parameter = self.instruction_at(at)?;
            if parameter[0] & 0xFFFF != op::FUNCTION_PARAMETER {
                break;
            }
            let Some(&argument) = arguments.next() else {
                return unsupported("too few arguments", w[3]);
            };
            // by name: variables are shared
            let passed = self.id(argument)?.clone();
            *self.id_mut(parameter[2])? = passed;
            at += parameter.len();
        }

        let width = self.flat(w[1]); // 0 for void
        let result: Vec<u32> = (0..width).map(|_| self.op1(Op::Var, self.zero)).collect();

        let outer = self.innermost;
        let outer_frame = std::mem::replace(
            &mut self.frame,
            Frame {
                result: result.clone(),
                ..Frame::default()
            },
        );
        self.function_body(def)?;
        self.frame = outer_frame;
        self.innermost = outer;
        if width != 0 {
            let copy = result.into_iter().map(|v| self.copy(v)).collect();
            self.define_value(w[2], copy)?;
            self.id_mut(w[2])?.ty = w[1];
        }
        Ok(())
    }
}
