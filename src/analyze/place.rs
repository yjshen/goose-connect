//! Rule S normalizes a bound plan. Rule E then schedules each live definition
//! once, at its first point of demand. Neither pass queries the execution engine.
use super::facts::{self, Columns, infer};
use super::simplify::{boolean, factors, same_pred, simplify};
use crate::ir::{DataType as T, Literal as L};
use crate::logical::*;
use crate::scalar::{Func as F, Test, Tpl};
use crate::{types, unsupported};
use std::collections::{HashMap, HashSet};
use tonic::Status;

pub(super) fn range_rows(start: i64, end: i64, step: i64) -> u64 {
    if (step > 0 && start < end) || (step < 0 && start > end) {
        start.abs_diff(end).div_ceil(step.unsigned_abs())
    } else {
        0
    }
}

pub fn place(r: &mut Read) -> Result<()> {
    normalize(r)?;
    schedule(r)?;
    verify_placed(r)
}

#[derive(Clone, Copy)]
pub(super) struct Rows {
    pub static_min_rows: u64,
    pub static_max_rows: u64,
}

impl Rows {
    pub(super) fn exact(n: u64) -> Self {
        Self { static_min_rows: n, static_max_rows: n }
    }
    fn slice(&mut self, count: Option<u64>, offset: u64) {
        let take = |n: u64| n.saturating_sub(offset).min(count.unwrap_or(u64::MAX));
        self.static_min_rows = take(self.static_min_rows);
        self.static_max_rows = take(self.static_max_rows);
    }
}

fn prune(ops: &mut Vec<Op>, output: &[Attr]) {
    let mut live: HashSet<_> = output.iter().map(|c| c.id).collect();
    for op in ops.iter_mut().rev() {
        match op {
            Op::Project(items) => {
                for (id, x) in items.iter().rev() {
                    if live.contains(id) {
                        x.refs(&mut live);
                    }
                }
                items.retain(|(id, x)| live.contains(id) && x.id() != Some(*id));
            }
            Op::Sort(keys) => live.extend(keys.iter().map(|k| k.id)),
            Op::Let(id, _) if !live.contains(id) => *op = Op::Project(vec![]),
            Op::Let(_, x) | Op::Filter(x) => x.refs(&mut live),
            _ => {}
        }
    }
    ops.retain(|op| !matches!(op, Op::Project(items) if items.is_empty()));
}

fn empty(output: &[Attr]) -> Vec<Op> {
    let mut seen = HashSet::new();
    vec![Op::Empty(output.iter().filter(|a| seen.insert(a.id)).map(|a| (a.id, a.ty.clone())).collect())]
}

fn record(id: Id, x: &Expr, cols: &mut Columns, aliases: &mut HashMap<Id, Expr>) {
    cols.insert(id, infer(x, cols));
    if x.atom() {
        aliases.insert(id, x.clone());
    }
}

// S1-S3 shrink live operators or reduce Filter-above-Sort inversions.
// S4-S8 shrink expressions or replace an alias with an atom. S9 runs once
// on the resulting filter list, so inferred guards never feed this loop.
fn normalize(r: &mut Read) -> Result<()> {
    loop {
        let before = r.plan.ops.clone();
        r.budget.charge(before.len())?;
        prune(&mut r.plan.ops, &r.output);
        // A counted consumer can stop after a prefix of passing rows.
        let last_slice = r.plan.ops.iter().rposition(|op| matches!(op, Op::Limit { .. }));
        let mut iter = std::mem::take(&mut r.plan.ops).into_iter();
        let first = iter.next().ok_or_else(|| Status::internal("missing source"))?;
        let mut cols = Columns::new();
        let mut rows = facts::source(&first, &mut cols).rows;
        let mut ops = vec![first];
        let mut aliases = HashMap::new();
        let mut previous_sort = None;
        for (index, op) in iter.enumerate() {
            match op {
                Op::Project(mut items) => {
                    for (id, x) in &mut items {
                        *x = simplify(
                            std::mem::replace(x, Expr::null(T::Null)),
                            false,
                            &aliases,
                            &mut r.budget,
                        )?;
                        record(*id, x, &mut cols, &mut aliases);
                        if x.produces_draw() {
                            previous_sort = None;
                        }
                    }
                    ops.push(Op::Project(items));
                }
                Op::Let(id, x) => {
                    let x = simplify(x, false, &aliases, &mut r.budget)?;
                    record(id, &x, &mut cols, &mut aliases);
                    ops.push(Op::Let(id, x));
                }
                Op::Filter(x) => {
                    let x = simplify(x, true, &aliases, &mut r.budget)?;
                    if let Some(pass) = boolean(&x) {
                        if !pass {
                            rows = Rows::exact(0);
                            break;
                        }
                        continue;
                    }
                    rows.static_min_rows = 0;
                    let predicate = infer(&x, &cols);
                    let all = last_slice.is_none_or(|i| i <= index + 1);
                    let can_move = !predicate.volatile && (!predicate.risk || all);
                    facts::refine(&x, &mut cols);
                    if !can_move {
                        previous_sort = None;
                    } else if let Some(i) = previous_sort {
                        // Definitions are lazy. Sort keys aren't demanded by
                        // the filter and retain their original bound ids.
                        let sort = ops.remove(i);
                        ops.push(Op::Filter(x));
                        previous_sort = Some(ops.len());
                        ops.push(sort);
                        continue;
                    }
                    ops.push(Op::Filter(x));
                }
                Op::Sort(keys) => {
                    let mut kept = vec![];
                    let mut unique = false;
                    for k in keys {
                        let f = cols.get(&k.id).ok_or_else(|| Status::internal("unknown sort key"))?;
                        if !unique && !f.constant {
                            kept.push(k);
                            unique = f.unique;
                        }
                    }
                    if rows.static_max_rows <= 1 || kept.is_empty() {
                        continue;
                    }
                    if let Some(i) = previous_sort {
                        ops.remove(i);
                    }
                    previous_sort = Some(ops.len());
                    ops.push(Op::Sort(kept));
                }
                Op::Limit { mut count, mut offset, .. } => {
                    if count.is_some_and(|n| n >= rows.static_max_rows.saturating_sub(offset)) {
                        count = None;
                    }
                    if count.is_none() && offset == 0 {
                        continue;
                    }
                    rows.slice(count, offset);
                    if rows.static_max_rows == 0 {
                        break;
                    }
                    previous_sort = None;
                    // A deterministic Project has no row demand of its own.
                    // Compose slices across it before considering the Range cap.
                    let split = ops
                        .iter()
                        .rposition(|op| match op {
                            Op::Project(items) => items.iter().any(|(_, x)| x.produces_draw()),
                            _ => true,
                        })
                        .expect("source precedes slice")
                        + 1;
                    let projections = ops.split_off(split);
                    if let Some(Op::Limit { count: prev, offset: skip, .. }) = ops.last() {
                        if let Some(n) = prev {
                            let left = n.saturating_sub(offset);
                            count = Some(count.unwrap_or(left).min(left));
                        }
                        offset = skip.saturating_add(offset);
                        ops.pop();
                    }
                    ops.push(Op::Limit { count, offset, order: vec![] });
                    ops.extend(projections);
                }
                _ => return Err(Status::internal("unexpected operator before placement")),
            }
        }
        if rows.static_max_rows == 0 {
            r.plan.ops = empty(&r.output);
            r.import = None;
            return Ok(());
        }
        r.plan.ops = ops;
        if before == r.plan.ops {
            return Ok(());
        }
    }
}

fn clamp(ops: &mut [Op]) {
    let Some((Op::Range { start, end, step, .. }, tail)) = ops.split_first_mut() else {
        return;
    };
    for op in tail {
        match op {
            Op::Project(_) => continue,
            Op::Limit { count: Some(n), offset, .. } => {
                let take = n.saturating_add(*offset);
                if take < range_rows(*start, *end, *step) {
                    *end = (*start as i128 + take as i128 * *step as i128) as i64;
                }
            }
            _ => {}
        }
        break;
    }
}

fn common_factor(op: F, args: &[Expr]) -> bool {
    let [left, right] = factors(op, args);
    left.iter().any(|x| !x.produces_draw() && right.iter().any(|y| same_pred(x, y)))
}

// Consult a producer's syntax without substituting it into the executable.
fn check_value(e: &Expr, cols: &Columns, producers: &HashMap<Id, Expr>) -> Result<()> {
    let Kind::Call(b, a) = &e.kind else { return Ok(()) };
    let producer = |i: usize| a[i].id().and_then(|id| producers.get(&id)).unwrap_or(&a[i]);
    let op = b.def.id;
    if matches!(op, F::And | F::Or)
        && infer(&a[0], cols).risk
        && a[1].foldable()
        && !a[1].atom()
        && !a[1].fallible()
    {
        return Err(unsupported("constant-fold", "unproved constant boolean guard"));
    }
    if matches!(op, F::And | F::Or) && infer(e, cols).risk && common_factor(op, a) {
        return Err(unsupported("boolean-factor", "common guard can suppress a partial term"));
    }
    if op == F::Cast
        && let Some(inner) = producer(0).call(F::Cast)
        && types::can_upcast(&inner[0].ty, &a[0].ty)
        && types::is_fractional(&a[0].ty)
        && inner[0].ty != a[0].ty
        && matches!((&inner[0].ty, &a[0].ty), (T::Long, _) | (T::Int, T::Float) | (T::Decimal(..), _))
    {
        return Err(unsupported("cast-chain", "lossy intermediate widening cast"));
    }
    if matches!(op, F::Add | F::Mul)
        && b.params.mode(&b.ctx) != Mode::Try
        && !(a[0].id().is_some() && a[0] == a[1])
        && (0..a.len()).any(|i| {
            matches!(&producer(i).kind, Kind::Call(child, _)
                if child.def.id == op && child.params.mode(&child.ctx) == b.params.mode(&b.ctx))
        })
    {
        if types::is_fractional(&e.ty) {
            return Err(unsupported("float-reassoc", "floating arithmetic chain"));
        }
        if types::is_integral(&e.ty) && infer(e, cols).risk {
            return Err(unsupported("reassociate", "unproved intermediate overflow"));
        }
    }
    Ok(())
}

fn reference(id: Id, x: &Expr) -> Expr {
    Expr { kind: Kind::Ref(id), ty: x.ty.clone(), nullable: x.nullable }
}

type Path = Vec<(Id, Test)>;

// A pending deterministic definition is forced at the first consumer, not
// the syntactic Project. Its recorded guard must dominate all later uses.
struct Placement<'a> {
    budget: &'a mut Budget,
    ops: Vec<Op>,
    cols: Columns,
    pending: HashMap<Id, Expr>,
    producers: HashMap<Id, Expr>,
    guards: HashMap<Id, Path>,
    prefixes: HashMap<Path, Id>,
    random_rows: bool,
    peer_rows: bool,
    prefix_risk: bool,
    filter_barrier: Option<Id>,
    project: bool,
    seed_scope: HashSet<i64>,
    seeds: HashSet<i64>,
}

impl Placement<'_> {
    fn put(&mut self, id: Id, x: Expr) -> Expr {
        let atom = reference(id, &x);
        let mut f = infer(&x, &self.cols);
        f.risk = false;
        self.cols.insert(id, f);
        self.ops.push(Op::Let(id, x));
        atom
    }

    fn slot(&mut self, x: Expr) -> Result<Expr> {
        let id = self.budget.id()?;
        Ok(self.put(id, x))
    }

    // Intern common guard prefixes. A CASE with n WHENs needs O(n) SQL,
    // including the "all earlier conditions missed" tests.
    fn guarded(&mut self, mut x: Expr, path: &[(Id, Test)]) -> Result<Expr> {
        if path.is_empty() {
            return Ok(x);
        }
        let (&(id, test), prefix) = path.split_last().unwrap();
        let guard = |id, test, x: Expr| Expr {
            ty: x.ty.clone(),
            nullable: x.nullable,
            kind: Kind::Guard(id, test, Box::new(x)),
        };
        x = guard(id, test, x);
        if !prefix.is_empty() {
            let prev = if let Some(i) = self.prefixes.get(prefix) {
                *i
            } else {
                let truth = self.guarded(Expr::lit(L::Boolean(true))?, prefix)?;
                let id = self.slot(truth)?.id().unwrap();
                self.prefixes.insert(prefix.to_vec(), id);
                id
            };
            x = guard(prev, Test::True, x);
        }
        Ok(x)
    }

    fn force(&mut self, id: Id, path: &[(Id, Test)]) -> Result<()> {
        if let Some(x) = self.pending.remove(&id) {
            let fact = infer(&x, &self.cols);
            let demand = if fact.risk || x.produces_draw() { path } else { &[] };
            let x = self.lower(x, demand)?;
            let x = self.guarded(x, demand)?;
            self.put(id, x);
            if !demand.is_empty() {
                self.guards.insert(id, demand.to_vec());
            }
        } else if self.guards.get(&id).is_some_and(|p| !path.starts_with(p)) {
            return Err(unsupported("shared-guard", "first use does not dominate all references"));
        }
        Ok(())
    }

    fn lower(&mut self, e: Expr, path: &[(Id, Test)]) -> Result<Expr> {
        check_value(&e, &self.cols, &self.producers)?;
        let (b, mut args) = match e.kind {
            Kind::Ref(id) => {
                self.force(id, path)?;
                return Ok(e);
            }
            Kind::Lit(_) => return Ok(e),
            Kind::With(id, x, body) => {
                self.cols.insert(id, infer(&x, &self.cols));
                self.pending.insert(id, *x);
                return self.lower(*body, path);
            }
            Kind::Call(b, args) => (b, args),
            Kind::Guard(..) => return Err(Status::internal("preexisting guard")),
        };
        if let Some(seed) = b.params.seed {
            if !self.project {
                return Err(unsupported("seed-position", "seeded draw outside projection"));
            }
            if !path.is_empty() {
                return Err(unsupported("seed-guard", "conditional seeded draw"));
            }
            if self.seed_scope.contains(&seed) {
                return Err(unsupported("seed-scope", "seed reused across projects"));
            }
            self.seeds.insert(seed);
        }
        let controls: HashSet<_> =
            b.contract.args.iter().flat_map(|s| s.when.iter().map(|(i, _)| *i)).collect();
        for slot in &b.contract.args {
            let i = slot.arg;
            let mut need = path.to_vec();
            for &(j, test) in &slot.when {
                if let Some(id) = args[j].id() {
                    need.push((id, test));
                } else if !matches!(args[j].kind, Kind::Lit(_)) {
                    return Err(Status::internal("missing control slot"));
                }
            }
            let x = std::mem::replace(&mut args[i], Expr::null(T::Null));
            let effect = x.fallible() || x.produces_draw();
            let mut x = self.lower(x, &need)?;
            if !x.atom() && (effect || controls.contains(&i) || slot.uses > 1) {
                x = self.guarded(x, &need)?;
                x = self.slot(x)?;
            } else if controls.contains(&i) && x.id().is_none() {
                // A known non-null ANSI divisor imposes no guard. Preserve
                // literal arguments that specialize a template.
                if x.nullable
                    || !matches!(b.def.id, F::Div | F::Rem | F::Quotient | F::Pmod)
                    || !matches!(b.params.mode(&b.ctx), Mode::Ansi)
                {
                    x = self.slot(x)?;
                }
            }
            args[i] = x;
        }
        let x = b.rebind(args)?;
        if let Kind::Call(bound, _) = &x.kind
            && bound.fallible
            && infer(&x, &self.cols).risk
        {
            if self.random_rows
                || infer(&x, &self.cols).volatile
                || path.iter().any(|(id, _)| self.cols.get(id).is_some_and(|c| c.volatile))
            {
                return Err(unsupported(
                    "random-guard",
                    "fallible input or demand depends on a volatile draw",
                ));
            }
            if self.peer_rows {
                return Err(unsupported("peer-limit", "failure depends on peer selection"));
            }
            self.prefix_risk = true;
        }
        Ok(x)
    }

    fn conjuncts(&mut self, x: Expr, terms: &mut Vec<Expr>) -> Result<()> {
        // Once split, an AND no longer exposes shared disjuncts to lower().
        if x.call(F::And).is_some() {
            check_value(&x, &self.cols, &self.producers)?;
        }
        match x.kind {
            Kind::With(id, value, body) => {
                // Bound ids are globally fresh. A shared key stays lazy and
                // every comparison in the body retains filter demand.
                self.cols.insert(id, infer(&value, &self.cols));
                self.pending.insert(id, *value);
                self.conjuncts(*body, terms)?;
            }
            Kind::Call(ref b, args) if b.def.id == F::And => {
                for arg in args {
                    self.conjuncts(arg, terms)?;
                }
            }
            _ => terms.push(x),
        }
        Ok(())
    }

    fn filter(&mut self, x: Expr, ctx: &Ctx) -> Result<()> {
        let mut terms = vec![];
        self.conjuncts(x, &mut terms)?;
        if terms.iter().skip(1).any(|term| term.foldable() && !term.atom())
            && terms.iter().any(|term| !term.foldable() && infer(term, &self.cols).risk)
        {
            return Err(unsupported("constant-fold", "unproved constant filter guard"));
        }
        // S9: only infer through null-intolerant paths. An early check
        // cannot force a nullable, partial producer past an earlier guard.
        let mut attrs = vec![];
        for x in &terms {
            // Only the top-level test asserts non-nullness. Nested tests
            // under NOT (for example) can accept a NULL argument.
            if let Some(args) = x.call(F::IsNotNull)
                && !args[0].atom()
            {
                nullable_inputs(&args[0], &mut attrs);
            } else {
                nullable_inputs(x, &mut attrs);
            }
        }
        let mut seen = HashSet::new();
        let mut checks = vec![];
        for a in attrs {
            let id = a.id().unwrap();
            let f = infer(a, &self.cols);
            if f.nonnull || !seen.insert(id) {
                continue;
            }
            // With keys are private expressions, never input attributes for S9.
            if self.pending.contains_key(&id) && !self.producers.contains_key(&id) {
                continue;
            }
            if f.risk && self.pending.contains_key(&id) {
                // A first, unconditional use already demands this producer.
                if !first_input(&terms[0], id) {
                    return Err(unsupported("notnull-guard", "unguarded nullable producer"));
                }
                continue;
            }
            checks.push(F::IsNotNull.bind(vec![a.clone()], ctx)?);
        }
        let mut path = vec![];
        let mut filter_risk = false;
        for term in checks.into_iter().chain(terms.iter().cloned()) {
            let term_risk = infer(&term, &self.cols).risk;
            let x = self.lower(term, &path)?;
            let x = self.guarded(x, &path)?;
            let atom = self.slot(x)?;
            let id = atom.id().unwrap();
            path.push((id, Test::True));
            self.random_rows |= self.cols[&id].volatile;
            filter_risk |= term_risk;
        }
        // Each later conjunct is NULL if any predecessor did not pass.
        // If an earlier filter had risk, keep this filter dependent on its
        // slot so GooseDB's predicate pushdown cannot hoist a total outer
        // filter ahead of an inner fallible filter.
        let id = path.last().unwrap().0;
        let pred = Expr { kind: Kind::Ref(id), ty: T::Boolean, nullable: true };
        let pred = if let Some(prev) = self.filter_barrier {
            Expr { kind: Kind::Guard(prev, Test::True, Box::new(pred)), ty: T::Boolean, nullable: true }
        } else {
            pred
        };
        self.ops.push(Op::Filter(pred));
        if filter_risk {
            self.filter_barrier = Some(id);
        }
        self.guards.retain(|_, p| !path.starts_with(p));
        // The guarded slots above still run on the original row domain.
        for term in &terms {
            facts::refine(term, &mut self.cols);
        }
        // Pending sort-key and projection definitions may predate the
        // filter. Refresh in definition order using the surviving domains.
        let mut ids = self.pending.keys().copied().collect::<Vec<_>>();
        ids.sort_unstable();
        for id in ids {
            let fact = infer(&self.pending[&id], &self.cols);
            self.cols.insert(id, fact);
        }
        Ok(())
    }
}

fn first_input(x: &Expr, id: Id) -> bool {
    match &x.kind {
        Kind::Ref(i) => *i == id,
        Kind::Call(b, args) => {
            b.contract.args.iter().any(|s| s.when.is_empty() && first_input(&args[s.arg], id))
        }
        _ => false,
    }
}

fn nullable_inputs<'a>(x: &'a Expr, attrs: &mut Vec<&'a Expr>) {
    match &x.kind {
        Kind::Ref(_) if x.nullable => attrs.push(x),
        Kind::Call(b, a) if b.null_intolerant => {
            for arg in a {
                nullable_inputs(arg, attrs);
            }
        }
        _ => {}
    }
}

fn schedule(r: &mut Read) -> Result<()> {
    clamp(&mut r.plan.ops);
    let mut ops = std::mem::take(&mut r.plan.ops).into_iter();
    let mut source = ops.next().ok_or_else(|| Status::internal("missing source"))?;
    if let Op::Values { rows, .. } = &mut source {
        // VALUES precedes every slot. Discharge foldable With keys here,
        // preserving the schema already derived from the original cells.
        let aliases = HashMap::new();
        let mut refs = HashSet::new();
        for cell in rows.iter_mut().flatten().filter(|x| !x.atom()) {
            let value = std::mem::replace(cell, Expr::null(T::Null));
            *cell = simplify(value, false, &aliases, &mut r.budget)?;
            cell.refs(&mut refs);
            if !refs.is_empty() {
                return Err(unsupported("local", "unfolded shared input in VALUES"));
            }
        }
    }
    let mut cols = Columns::new();
    let facts::SourceProperties { mut rows, has_ordinal } = facts::source(&source, &mut cols);
    let mut p = Placement {
        budget: &mut r.budget,
        ops: vec![source],
        cols,
        pending: HashMap::new(),
        producers: HashMap::new(),
        guards: HashMap::new(),
        prefixes: HashMap::new(),
        random_rows: false,
        peer_rows: false,
        prefix_risk: false,
        filter_barrier: None,
        project: false,
        seed_scope: HashSet::new(),
        seeds: HashSet::new(),
    };
    let mut order = vec![];
    let mut unique = has_ordinal;
    let mut random_order = false;
    for op in ops {
        if !has_ordinal && op.exprs().iter().any(|x| seeded(x)) {
            return Err(unsupported("seed-source", "source has no row ordinal"));
        }
        match op {
            Op::Project(items) => {
                if !has_ordinal && items.iter().any(|(_, x)| x.produces_draw()) {
                    return Err(unsupported("draw-scan", "volatile projection on a file scan"));
                }
                let mut pinned = false;
                p.project = true;
                for (id, x) in items {
                    let fact = infer(&x, &p.cols);
                    p.cols.insert(id, fact);
                    let produces_draw = x.produces_draw();
                    if !produces_draw {
                        p.producers.insert(id, x.clone());
                    }
                    p.pending.insert(id, x);
                    if produces_draw {
                        pinned = true;
                        p.force(id, &[])?;
                    }
                }
                p.project = false;
                if pinned {
                    p.seed_scope.extend(p.seeds.drain());
                    p.filter_barrier = None;
                    p.ops.push(Op::Boundary);
                }
            }
            Op::Let(id, x) => {
                p.cols.insert(id, infer(&x, &p.cols));
                p.pending.insert(id, x);
            }
            Op::Filter(x) => {
                p.filter(x, &r.rules.ctx)?;
                rows.static_min_rows = 0;
            }
            Op::Sort(keys) => {
                // D1-B. A secondary key is demanded only on ties. S3 has
                // already discarded suffixes behind a proven unique prefix.
                unique = false;
                random_order = false;
                for (i, k) in keys.iter().enumerate() {
                    let f = *p.cols.get(&k.id).ok_or_else(|| Status::internal("unknown sort key"))?;
                    if f.risk && (i > 0 || rows.static_min_rows < 2) {
                        return Err(unsupported("sort-key-lazy", "unproved comparator demand"));
                    }
                    p.force(k.id, &[])?;
                    unique |= f.unique;
                    random_order |= f.volatile;
                }
                p.prefix_risk = false;
                p.filter_barrier = None;
                order = keys;
                p.ops.push(Op::Sort(order.clone()));
            }
            Op::Limit { count, offset, .. } => {
                // D2-A. Only a counted stop strictly before the maximum
                // can expose a failure after the last requested row.
                let binding = count.is_some_and(|n| n.saturating_add(offset) < rows.static_max_rows);
                if binding && p.prefix_risk {
                    return Err(unsupported("limit-prefix", "unproved stopping row for a partial input"));
                }
                if binding || offset > 0 {
                    p.peer_rows |= !unique;
                    p.random_rows |= random_order;
                }
                let mut keys = order.clone();
                if has_ordinal && (!unique || keys.is_empty()) {
                    keys.push(SortKey { id: 0, desc: false, first: true });
                }
                p.filter_barrier = None;
                p.ops.push(Op::Limit { count, offset, order: keys });
                rows.slice(count, offset);
            }
            _ => return Err(Status::internal("unexpected operator during placement")),
        }
    }
    // A direct output demands the whole column even if a conditional
    // consumer appears earlier in the select list.
    let mut used = HashSet::new();
    for x in p.pending.values() {
        x.refs(&mut used);
    }
    for a in r.output.iter().filter(|a| used.contains(&a.id)).chain(&r.output) {
        p.force(a.id, &[])?;
    }
    if let [Op::Scan(scan), tail @ ..] = p.ops.as_mut_slice() {
        // Placement has eliminated unused definitions. Count only actual
        // consumers, including private sort keys and guarded predicates.
        let mut live: HashSet<_> = r.output.iter().map(|a| a.id).collect();
        for op in tail.iter() {
            if let Op::Sort(keys) = op {
                live.extend(keys.iter().map(|k| k.id));
            }
            for x in op.exprs() {
                x.refs(&mut live);
            }
        }
        if needs_anchor(tail) {
            let anchor = scan
                .columns
                .iter()
                .filter(|c| c.can_anchor())
                .min_by_key(|c| !live.contains(&c.id))
                .ok_or_else(|| unsupported("scan-raise-anchor", "no common scalar file column"))?;
            scan.row_anchor = Some(anchor.id);
            live.insert(anchor.id);
        }
        scan.columns.retain(|c| live.contains(&c.id));
    }
    r.plan = Plan { ops: p.ops, order };
    Ok(())
}

fn seeded(x: &Expr) -> bool {
    x.any(|b| b.params.seed.is_some() || b.body.any(|t| matches!(t, Tpl::Seeded(_))))
}

fn needs_anchor(ops: &[Op]) -> bool {
    ops.iter().flat_map(Op::exprs).any(|x| x.any(|b| b.body.any(|t| matches!(t, Tpl::Raise(..)))))
}

fn verify_placed(r: &Read) -> Result<()> {
    let has_ordinal =
        matches!(r.plan.ops.first(), Some(Op::Range { .. } | Op::One | Op::Local { .. } | Op::Values { .. }));
    let mut effective_order: &[SortKey] = &[];
    let mut unique = false;
    let mut cols = Columns::new();
    let mut definitions = HashMap::new();
    let mut passed = HashSet::new();
    // Column zero is the private source ordinal. Only slicing may read it.
    let mut ids = HashSet::new();
    let mut occurrences = HashSet::new();
    let mut calls = HashSet::new();
    // Independently reconstruct the paths from emitted CASE guards. A TRUE
    // prefix slot abbreviates the path of its guarded literal TRUE.
    #[derive(Default)]
    struct Guards {
        required: HashMap<Id, Path>,
        prefixes: HashMap<Id, Path>,
    }
    impl Guards {
        fn check(&self, id: Id, path: &[(Id, Test)]) -> Result<()> {
            if self.required.get(&id).is_some_and(|p| !path.starts_with(p)) {
                return Err(Status::internal("guard does not dominate use"));
            }
            Ok(())
        }

        fn enter(&self, path: &mut Path, id: Id, test: Test) -> Result<()> {
            if test == Test::True
                && let Some(prefix) = self.prefixes.get(&id)
            {
                path.extend_from_slice(prefix);
            } else {
                self.check(id, path)?;
                path.push((id, test));
            }
            Ok(())
        }
    }
    let mut guards = Guards::default();
    fn verify(
        x: &Expr,
        ids: &HashSet<Id>,
        occurrences: &mut HashSet<OccurrenceId>,
        calls: &mut HashSet<*const crate::scalar::Bound>,
        guards: &Guards,
        path: &mut Path,
    ) -> Result<()> {
        match &x.kind {
            Kind::Ref(id) if !ids.contains(id) => return Err(Status::internal("dangling reference")),
            Kind::Ref(id) => guards.check(*id, path)?,
            Kind::With(..) => return Err(Status::internal("unplaced shared input")),
            Kind::Guard(c, test, body) => {
                if !ids.contains(c) {
                    return Err(Status::internal("dangling guard"));
                }
                guards.enter(path, *c, *test)?;
                verify(body, ids, occurrences, calls, guards, path)?;
            }
            Kind::Call(b, a) => {
                b.verify(a, &x.ty, x.nullable)?;
                if b.occurrence_id.is_some_and(|o| !occurrences.insert(o))
                    || (b.fallible || x.produces_draw()) && !calls.insert(std::sync::Arc::as_ptr(b))
                {
                    return Err(Status::internal("duplicated effectful definition"));
                }
                for slot in &b.contract.args {
                    let arg = &a[slot.arg];
                    let mut need = path.clone();
                    for &(i, test) in &slot.when {
                        if let Some(id) = a[i].id() {
                            guards.enter(&mut need, id, test)?;
                        }
                    }
                    if arg.fallible() || arg.produces_draw() {
                        return Err(Status::internal("effectful operand needs a slot"));
                    }
                    verify(arg, ids, occurrences, calls, guards, &mut need)?;
                }
            }
            _ => {}
        }
        Ok(())
    }
    for (i, op) in r.plan.ops.iter().enumerate() {
        for x in op.exprs() {
            if !has_ordinal && seeded(x) {
                return Err(Status::internal("seeded expression without source ordinal"));
            }
            let mut path = Vec::new();
            if let Op::Filter(term) = op {
                // Only a previously passed filter can act as a pushdown barrier.
                // Check it in the incoming domain, before granting any new facts.
                let terminal = match &term.kind {
                    Kind::Guard(prev, Test::True, body) if passed.contains(prev) => {
                        guards.check(*prev, &[])?;
                        body.as_ref()
                    }
                    Kind::Ref(_) => term,
                    _ => return Err(Status::internal("invalid filter barrier")),
                };
                let id = terminal.id().ok_or_else(|| Status::internal("invalid filter terminal"))?;
                if !matches!(r.plan.ops[..i].last(), Some(Op::Let(last, x)) if id == *last && x.ty == T::Boolean)
                {
                    return Err(Status::internal("filter must consume its terminal slot"));
                }
                // A guarded terminal is NULL off-path. Only its truth as the
                // entire predicate establishes the path for subsequent uses.
                path = guards.required.get(&id).cloned().unwrap_or_default();
                verify(terminal, &ids, &mut occurrences, &mut calls, &guards, &mut path)?;
                path.push((id, Test::True));
                for &(slot, test) in &path {
                    if test == Test::True
                        && let Some(&expr) = definitions.get(&slot)
                    {
                        facts::refine(expr, &mut cols);
                    }
                }
                guards.required.retain(|_, p| !path.starts_with(p));
                passed.insert(id);
                continue;
            }
            verify(x, &ids, &mut occurrences, &mut calls, &guards, &mut path)?;
            if let Op::Let(id, _) = op {
                let mut body = x;
                while let Kind::Guard(_, _, value) = &body.kind {
                    body = value;
                }
                definitions.insert(*id, body);
                if path.is_empty() {
                    continue;
                }
                if boolean(body) == Some(true) {
                    guards.prefixes.insert(*id, path.clone());
                }
                guards.required.insert(*id, path);
            }
        }
        if let Op::Sort(keys) | Op::Limit { order: keys, .. } = op {
            for key in keys {
                guards.check(key.id, &[])?;
            }
        }
        match op {
            Op::Range { id, .. } if i == 0 && ids.insert(*id) => {}
            Op::One if i == 0 => {}
            Op::Local { columns, ord, .. } | Op::Values { columns, ord, .. }
                if i == 0 && ids.insert(*ord) && columns.iter().all(|id| ids.insert(*id)) => {}
            Op::Scan(scan) if i == 0 => {
                if scan.inputs.is_empty()
                    || !scan
                        .columns
                        .iter()
                        .all(|c| c.id != 0 && ids.insert(c.id) && c.names.len() == scan.inputs.len())
                    || scan.row_anchor.is_some() != needs_anchor(&r.plan.ops)
                    || scan
                        .row_anchor
                        .is_some_and(|id| !scan.columns.iter().any(|c| c.id == id && c.can_anchor()))
                {
                    return Err(Status::internal("invalid scan columns or row anchor"));
                }
            }
            Op::Empty(cols) if i == 0 && cols.iter().all(|(id, _)| ids.insert(*id)) => {}
            Op::Let(id, expr) if i > 0 && ids.insert(*id) => {
                cols.insert(*id, infer(expr, &cols));
            }
            Op::Sort(keys) if i > 0 && !keys.is_empty() && keys.iter().all(|k| ids.contains(&k.id)) => {
                effective_order = keys;
                unique = keys.iter().any(|k| cols.get(&k.id).is_some_and(|f| f.unique));
            }
            Op::Limit { order, .. } if i > 0 => {
                let valid = match order.strip_prefix(effective_order) {
                    Some([]) => !has_ordinal || unique,
                    Some([SortKey { id: 0, desc: false, first: true }]) => has_ordinal,
                    _ => false,
                };
                if !valid {
                    return Err(Status::internal("invalid slice order"));
                }
            }
            Op::Filter(_) if i > 0 => {}
            Op::Boundary if i > 0 && has_ordinal => {}
            _ => return Err(Status::internal("invalid single-source pipeline")),
        }
        if i == 0 {
            facts::source(op, &mut cols);
        }
    }
    if r.plan.ops.is_empty()
        || r.plan.order != effective_order
        || ids.contains(&0)
        || r.output.iter().any(|a| !ids.contains(&a.id) || guards.required.contains_key(&a.id))
        || r.plan.order.iter().any(|k| !ids.contains(&k.id))
    {
        return Err(Status::internal("dangling output"));
    }
    Ok(())
}

#[cfg(test)]
mod tests;
