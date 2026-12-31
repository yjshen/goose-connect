//! Bind one SELECT at a time. The binder's output remains the input scope
//! until every grouped expression and private aggregate has been resolved.
use super::*;

#[derive(Default, PartialEq)]
enum Clause {
    #[default]
    Select,
    Having,
    Order,
}

#[derive(Default)]
pub(super) struct Grouping {
    keys: Vec<(E, Attr)>,
    calls: Vec<(Id, AggCall)>,
    output: Vec<Attr>,
    clause: Clause,
    plan_id: Option<i64>,
    key_inputs: std::collections::HashSet<Id>,
}

impl Grouping {
    // ORDER BY resolves output names even inside a larger key expression.
    // Duplicate aliases do not mask an unambiguous grouping key.
    fn order_alias(&self, e: &E) -> Option<&Attr> {
        let E::Column { name, plan_id } = e else { return None };
        if self.clause != Clause::Order || plan_id.is_some() && *plan_id != self.plan_id {
            return None;
        }
        let mut matches = self.output.iter().filter(|a| matches_column(a, name));
        let first = matches.next()?;
        matches.all(|a| a.id == first.id).then_some(first)
    }
}

fn function(name: &str) -> Option<AggFunc> {
    Some(match name.to_ascii_lowercase().as_str() {
        "count" => AggFunc::Count,
        "min" => AggFunc::Min,
        "max" => AggFunc::Max,
        "sum" => AggFunc::Sum,
        "avg" | "mean" => AggFunc::Avg,
        _ => return None,
    })
}

fn first(e: &E) -> Option<&E> {
    match e {
        E::Function { name, .. } if function(name).is_some() => Some(e),
        E::Function { args, .. } => args.iter().find_map(first),
        E::Alias { expr, .. } | E::MultiAlias { expr, .. } | E::Cast { expr, .. } => first(expr),
        // Window bodies have a different input domain.
        _ => None,
    }
}

pub(super) fn contains(e: &E) -> bool {
    first(e).is_some()
}

pub(super) fn key_type(t: &T) -> bool {
    types::is_integral(t) || matches!(t, T::Boolean | T::String | T::Date | T::Timestamp)
}

impl AggFunc {
    pub(super) fn signature(self, arg: Option<&Expr>) -> Option<(T, bool)> {
        match (self, arg) {
            (Self::CountStar, None) | (Self::Count, Some(_)) => Some((T::Long, false)),
            (Self::Min | Self::Max, Some(x)) if key_type(&x.ty) => Some((x.ty.clone(), true)),
            (Self::Sum, Some(x)) if types::is_integral(&x.ty) => Some((T::Long, true)),
            (Self::Avg, Some(x)) if types::is_integral(&x.ty) => Some((T::Double, true)),
            _ => None,
        }
    }
}

fn simple_name(name: &str) -> bool {
    name.starts_with(|c: char| c.is_ascii_alphabetic() || c == '_')
        && name.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_')
}

fn unalias(e: &E) -> &E {
    if let E::Alias { expr, .. } = e { expr } else { e }
}

impl Binder<'_> {
    fn push_aggregate(&mut self, keys: Items, calls: Vec<(Id, AggCall)>, output: Vec<Attr>) {
        self.read.plan.aggregates.push(AggregateStage {
            bound_keys: keys.len(),
            anchor: None,
            private_count: None,
        });
        self.read.plan.ops.push(Op::Aggregate { keys, calls });
        self.read.output = output;
        self.order_input.clear();
        self.hidden.clear();
    }

    pub(super) fn distinct(&mut self) -> Result<()> {
        if self.read.output.is_empty() {
            return Err(unsupported("empty-project", "zero-column DISTINCT"));
        }
        let mut keys = vec![];
        let mut output = self.read.output.clone();
        for a in &mut output {
            if !key_type(&a.ty) {
                return Err(unsupported("aggregate-call", "DISTINCT key type"));
            }
            let x = a.reference();
            a.id = self.read.budget.id()?;
            keys.push((a.id, x));
        }
        self.push_aggregate(keys, vec![], output);
        Ok(())
    }

    // Compare the entire key before considering aliases or its subexpressions.
    // Column identity is resolved, literal identity is bit-exact. Commute
    // only simple integral/boolean operands, never reassociate subtrees.
    fn same_key(&self, a: &E, b: &E, g: &Grouping) -> Result<bool> {
        Ok(match (a, b) {
            (E::Column { name, plan_id }, E::Column { name: n, plan_id: p }) => {
                if g.order_alias(a).is_some() {
                    return Ok(false);
                }
                let Some(input) = self.column(name, *plan_id)? else { return Ok(false) };
                self.column(n, *p)?.is_some_and(|key| key.id == input.id)
            }
            (
                E::Function { name, args, distinct: false },
                E::Function { name: n, args: other, distinct: false },
            ) if name.eq_ignore_ascii_case(n) && args.len() == other.len() => {
                if let [l, r] = args.as_slice()
                    && matches!(name.to_ascii_lowercase().as_str(), "+" | "*" | "=" | "==" | "and" | "or")
                    && self.commutable_atom(l, g)?
                    && self.commutable_atom(r, g)?
                    && self.same_key(l, &other[1], g)?
                    && self.same_key(r, &other[0], g)?
                {
                    return Ok(true);
                }
                for (x, y) in args.iter().zip(other) {
                    if !self.same_key(x, y, g)? {
                        return Ok(false);
                    }
                }
                true
            }
            (E::Cast { expr, to, mode, .. }, E::Cast { expr: x, to: t, mode: m, .. }) => {
                to == t && mode == m && self.same_key(expr, x, g)?
            }
            (E::Literal(l), E::Literal(r)) => l == r,
            _ => false,
        })
    }

    fn commutable_atom(&self, e: &E, g: &Grouping) -> Result<bool> {
        Ok(match e {
            // A reference to this aggregate's output cannot match an input key.
            E::Column { name, plan_id } if g.order_alias(e).is_none() => {
                self.column(name, *plan_id)?.is_some_and(|a| types::is_integral(&a.ty) || a.ty == T::Boolean)
            }
            E::Literal(l) => facts::integer(l).is_some() || matches!(l, L::Boolean(_)),
            _ => false,
        })
    }

    fn aggregate_arg(&mut self, e: &E) -> Result<(String, AggFunc, Option<Expr>)> {
        let E::Function { name, args, distinct } = e else { unreachable!() };
        if *distinct {
            return Err(unsupported("distinct-call", "DISTINCT aggregate argument"));
        }
        if args.iter().any(contains) {
            return Err(analysis("NESTED_AGGREGATE_FUNCTION", []));
        }
        let name = name.to_ascii_lowercase();
        let func = function(&name).expect("ordinary aggregate");
        let [arg] = args.as_slice() else {
            return Err(unsupported("aggregate-call", "expected one aggregate argument"));
        };
        if func == AggFunc::Count && matches!(arg, E::Star { target: None, plan_id: None }) {
            return Ok(("count(1)".into(), AggFunc::CountStar, None));
        }
        let (label, x) = self.expr(arg)?;
        if x.produces_draw() {
            return Err(analysis(
                "AGGREGATE_FUNCTION_WITH_NONDETERMINISTIC_EXPRESSION",
                [format!("\"{name}({label})\"")],
            ));
        }
        Ok((format!("{name}({label})"), func, Some(x)))
    }

    // Catalyst distinguishes a display label from Expression.sql (qualified
    // attributes and implicit casts). Refuse unverified diagnostic shapes.
    fn diagnostic_call(&mut self, e: &E) -> Result<(String, String)> {
        let unknown = || unsupported("aggregate-call", "unproved aggregate diagnostic");
        let E::Function { name, args, .. } = e else { return Err(unknown()) };
        if function(name).is_none() {
            return Err(unknown());
        }
        let (label, ..) = self.aggregate_arg(e)?;
        let sql = match &args[0] {
            E::Column { name: parts, plan_id } => {
                let column = self.column(parts, *plan_id)?.ok_or_else(unknown)?;
                let qualifier = column.qualifier.as_deref();
                if !simple_name(&column.name) || qualifier.is_some_and(|q| !simple_name(q)) {
                    return Err(unknown());
                }
                let prefix = qualifier.map(|q| format!("{q}.")).unwrap_or_default();
                format!("{}({prefix}{})", name.to_ascii_lowercase(), column.name)
            }
            E::Star { .. } | E::Literal(L::Int(_)) => label.clone(),
            _ => return Err(unknown()),
        };
        Ok((label, sql))
    }

    fn invalid_expression(&mut self, e: &E, calls: &mut Vec<(String, String)>) -> Result<String> {
        match e {
            E::Function { name, .. } if function(name).is_some() => {
                let call = self.diagnostic_call(e)?;
                let label = call.0.clone();
                calls.push(call);
                Ok(label)
            }
            E::Literal(l) if facts::integer(l).is_some() => Ok(types::literal(l)?.name),
            E::Function { name, args, distinct: false }
                if args.len() == 2
                    && matches!(
                        name.to_ascii_lowercase().as_str(),
                        "+" | "-" | "*" | "=" | "==" | ">" | ">=" | "<" | "<=" | "and" | "or"
                    ) =>
            {
                let l = self.invalid_expression(&args[0], calls)?;
                let r = self.invalid_expression(&args[1], calls)?;
                let op = if name == "==" { "=" } else { name };
                Ok(format!("({l} {} {r})", op.to_ascii_uppercase()))
            }
            _ => Err(unsupported("aggregate-call", "unproved operator diagnostic")),
        }
    }

    pub(super) fn invalid_aggregate(&mut self, operator: &str, e: &E) -> Result<Status> {
        let mut calls = vec![];
        let label = self.invalid_expression(e, &mut calls)?;
        if operator == "Filter" {
            if !matches!(e, E::Function { name, .. } if matches!(name.to_ascii_lowercase().as_str(),
                "=" | "==" | ">" | ">=" | "<" | "<=" | "and" | "or"))
            {
                return Err(unsupported("aggregate-call", "unproved WHERE predicate type"));
            }
            let list = calls.into_iter().map(|(_, sql)| sql).collect::<Vec<_>>().join(", ");
            return Ok(analysis("INVALID_WHERE_CONDITION", [format!("\"{label}\""), list]));
        }
        let list = calls.into_iter().map(|(label, _)| format!("\"{label}\"")).collect::<Vec<_>>().join(", ");
        Ok(analysis("UNSUPPORTED_EXPR_FOR_OPERATOR", [operator.into(), list]))
    }

    pub(super) fn group_slot(&mut self, e: &E, g: &mut Grouping) -> Result<Option<(String, Expr)>> {
        if let E::Function { name, .. } = e
            && function(name).is_some()
        {
            let (label, func, arg) = self.aggregate_arg(e)?;
            let (ty, nullable) = func
                .signature(arg.as_ref())
                .ok_or_else(|| unsupported("aggregate-call", format!("unsupported {name} input")))?;
            let call = AggCall { func, arg, ty: ty.clone(), nullable, proof: None };
            let id = if let Some((id, _)) = g.calls.iter().find(|(_, c)| *c == call) {
                *id
            } else {
                let id = self.read.budget.id()?;
                g.calls.push((id, call));
                id
            };
            return Ok(Some((label, Expr { kind: Kind::Ref(id), ty, nullable })));
        }
        if let Some(a) = g.order_alias(e) {
            return Ok(Some((a.name.clone(), a.reference())));
        }
        for (key, a) in &g.keys {
            if self.same_key(e, key, g)? {
                // A commuted projection keeps its own Catalyst label.
                let label = if e == key { a.name.clone() } else { self.expr(e)?.0 };
                return Ok(Some((label, a.reference())));
            }
        }
        if let E::Column { name, plan_id } = e {
            let input = self.column(name, *plan_id)?;
            if input.is_some_and(|a| g.key_inputs.contains(&a.id)) {
                // An enclosing expression may be semantically equal to a
                // key. Do not diagnose it or rebind a child to a HAVING alias.
                return Err(unsupported("aggregate-call", "unproved grouping expression"));
            }
            if g.clause != Clause::Select
                && plan_id.is_none()
                && let Some(a) = lookup(&g.output, name)?
            {
                return Ok(Some((a.name.clone(), a.reference())));
            }
            if let Some(col) = input {
                if g.clause != Clause::Select {
                    return Err(unsupported("aggregate-call", "ungrouped column outside SELECT"));
                }
                if g.keys.is_empty() {
                    return Err(analysis("MISSING_GROUP_BY", []));
                }
                let n = &col.name;
                return Err(analysis(
                    "MISSING_AGGREGATION",
                    [format!("\"{n}\""), format!("\"any_value({n})\"")],
                ));
            }
        }
        Ok(None)
    }

    fn group_key<'a>(&mut self, key: &'a E, select: &'a [E], retained: &'a [E]) -> Result<&'a E> {
        let mut e = unalias(key);
        if let E::Literal(L::Int(n)) = e {
            // Connect retains the grouping columns ahead of the measures.
            if select.iter().any(|x| matches!(x, E::Star { .. })) {
                return Err(unsupported("aggregate-call", "ordinal requires star expansion"));
            }
            let item = retained.iter().chain(select).nth((i64::from(*n) - 1) as usize).ok_or_else(|| {
                plain_analysis(
                    "GROUP_BY_POS_OUT_OF_RANGE",
                    [n.to_string(), (retained.len() + select.len()).to_string()],
                )
            })?;
            if contains(item) {
                let (label, sql) = self.diagnostic_call(unalias(item))?;
                let alias = if let E::Alias { name, .. } = item { name } else { &label };
                let alias = if simple_name(alias) {
                    alias.clone()
                } else {
                    format!("`{}`", alias.replace('`', "``"))
                };
                return Err(plain_analysis(
                    "GROUP_BY_POS_AGGREGATE",
                    [n.to_string(), format!("{sql} AS {alias}")],
                ));
            }
            e = unalias(item);
        } else if let E::Column { name, plan_id: None } = e
            && name.len() == 1
            && self.column(name, None)?.is_none()
        {
            let mut found = false;
            for item in select {
                let matches = match item {
                    E::Alias { name: alias, .. } => alias.eq_ignore_ascii_case(&name[0]),
                    E::Literal(_) => self.expr(item)?.0.eq_ignore_ascii_case(&name[0]),
                    _ => false,
                };
                if matches {
                    if found {
                        return Err(unsupported("aggregate-call", "duplicate GROUP BY alias"));
                    }
                    e = unalias(item);
                    found = true;
                }
            }
        }
        if contains(e) {
            let (_, sql) = self.diagnostic_call(e)?;
            return Err(analysis("GROUP_BY_AGGREGATE", [sql]));
        }
        Ok(e)
    }

    pub(super) fn aggregate(
        &mut self,
        group: Vec<E>,
        select: Vec<E>,
        keep: bool,
        having: Option<E>,
        sort: Option<(Vec<ir::SortOrder>, bool)>,
        plan_id: Option<i64>,
    ) -> Result<()> {
        let mut g = Grouping { plan_id, ..Default::default() };
        let mut keys = vec![];
        let mut items = vec![];
        // Nested references to SELECT aliases in a key require a separate
        // lateral-alias pass. Direct aliases are handled by group_key.
        self.lateral.extend(select.iter().filter_map(|e| match e {
            E::Alias { name, .. } => Some(name.clone()),
            _ => None,
        }));
        for original in &group {
            let key = self.group_key(original, &select, if keep { &group } else { &[] })?;
            let (mut name, x) = self.expr(key)?;
            if keep && let E::Alias { name: alias, .. } = original {
                check_names([alias])?;
                name = alias.clone();
            }
            if !key_type(&x.ty) || x.produces_draw() {
                return Err(unsupported("aggregate-call", "unsupported grouping key"));
            }
            let mut a = self.attr(name, x.ty.clone(), x.nullable)?;
            if let E::Column { name, plan_id } = key {
                a.qualifier = self.column(name, *plan_id)?.and_then(|c| c.qualifier.clone());
            }
            x.refs(&mut g.key_inputs);
            keys.push((a.id, x));
            if keep && matches!(unalias(original), E::Literal(L::Int(_))) {
                // An ordinal changes the GROUP BY key, never the retained SELECT literal.
                let (label, literal) = self.expr(original)?;
                let output = self.attr(label, literal.ty.clone(), literal.nullable)?;
                items.push((output.id, literal));
                g.output.push(output);
            } else if keep {
                g.output.push(a.clone());
            }
            g.keys.push((key.clone(), a));
        }
        self.lateral.clear();
        for e in &select {
            let (label, x) = self.scoped_expr(e, Some(&mut g))?;
            let name = project_name(e, label);
            if matches!(e, E::Alias { .. }) {
                check_names([&name])?;
                self.lateral.push(name.clone());
            }
            let a = if let Some(id) = x.id()
                && !matches!(e, E::Alias { .. })
            {
                let qualifier =
                    g.keys.iter().find(|(_, a)| a.id == id).and_then(|(_, a)| a.qualifier.clone());
                Attr { id, name, ty: x.ty, nullable: x.nullable, qualifier }
            } else {
                let a = self.attr(name, x.ty.clone(), x.nullable)?;
                items.push((a.id, x));
                a
            };
            g.output.push(a);
        }
        if g.output.is_empty() {
            return Err(unsupported("empty-project", "empty aggregate output"));
        }
        self.lateral.clear();
        g.clause = Clause::Having;
        let predicate = having.as_ref().map(|e| self.scoped_expr(e, Some(&mut g))).transpose()?;
        g.clause = Clause::Order;
        let mut order = vec![];
        if let Some((sort, _)) = sort {
            for k in sort {
                let id = if let E::Literal(L::Int(n)) = k.expr {
                    g.output
                        .get((i64::from(n) - 1) as usize)
                        .ok_or_else(|| {
                            analysis("ORDER_BY_POS_OUT_OF_RANGE", [n.to_string(), g.output.len().to_string()])
                        })?
                        .id
                } else {
                    let (_, x) = self.scoped_expr(&k.expr, Some(&mut g))?;
                    if let Some(id) = x.id() {
                        id
                    } else {
                        let id = self.read.budget.id()?;
                        items.push((id, x));
                        id
                    }
                };
                order.push(SortKey { id, desc: k.desc, first: k.nulls_first.unwrap_or(!k.desc) });
            }
        }
        self.push_aggregate(keys, g.calls, g.output);
        // Project definitions are lazy. Only aliases needed by HAVING are
        // demanded before the filter; other scalar work stays above it.
        if !items.is_empty() {
            self.read.plan.ops.push(Op::Project(items));
        }
        if let Some((label, x)) = predicate {
            let x = types::implicit_cast(x, &T::Boolean, &self.read.rules.ctx)?;
            self.filter(label, x)?;
        }
        if !order.is_empty() {
            self.read.plan.ops.push(Op::Sort(order));
        }
        Ok(())
    }
}
