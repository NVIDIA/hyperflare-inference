/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Brace-delimited calls with bare keys and `<|"|>`-quoted strings.

use crate::{Result, output::tagged::Candidate};
use serde_json::{Map, Value};
use std::collections::{HashMap, HashSet};

const QUOTE: &str = "<|\"|>";
const MAX_VALUE_DEPTH: usize = 128;
const MAX_SCHEMA_DEPTH: usize = 128;
const MAX_SCHEMA_BRANCHES: usize = 256;
const MAX_SCHEMA_GROUP_POINTERS: usize = 4096;
const MAX_RESOLVER_POINTERS: usize = 32_768;
const MAX_RESOLVER_WORK: usize = 131_072;

static TRUE_SCHEMA: Value = Value::Bool(true);

fn consume_work(budget: &mut usize, cost: usize) -> bool {
    if *budget < cost {
        *budget = 0;
        return false;
    }
    *budget -= cost;
    true
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct TypeMask(u8);

impl TypeMask {
    const EMPTY: Self = Self(0);
    const NULL: Self = Self(1 << 0);
    const BOOLEAN: Self = Self(1 << 1);
    const INTEGER: Self = Self(1 << 2);
    const NUMBER: Self = Self(1 << 3);
    const STRING: Self = Self(1 << 4);
    const ARRAY: Self = Self(1 << 5);
    const OBJECT: Self = Self(1 << 6);
    const ALL: Self = Self(0x7f);

    fn from_name(name: &str) -> Self {
        match name {
            "null" => Self::NULL,
            "boolean" => Self::BOOLEAN,
            "integer" => Self::INTEGER,
            "number" => Self(Self::INTEGER.0 | Self::NUMBER.0),
            "string" => Self::STRING,
            "array" => Self::ARRAY,
            "object" => Self::OBJECT,
            _ => Self::EMPTY,
        }
    }

    fn from_value(value: &Value) -> Self {
        match value {
            Value::Null => Self::NULL,
            Value::Bool(_) => Self::BOOLEAN,
            Value::Number(n) if is_json_integer(n) => Self::INTEGER,
            Value::Number(_) => Self::NUMBER,
            Value::String(_) => Self::STRING,
            Value::Array(_) => Self::ARRAY,
            Value::Object(_) => Self::OBJECT,
        }
    }

    const fn contains(self, other: Self) -> bool {
        self.0 & other.0 != 0
    }

    const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    const fn intersect(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }

    fn matches_scalar(self, value: &Value) -> bool {
        match value {
            Value::Null => self.contains(Self::NULL),
            Value::Bool(_) => self.contains(Self::BOOLEAN),
            Value::Number(n) if is_json_integer(n) => self.contains(Self::INTEGER),
            Value::Number(_) => self.contains(Self::NUMBER),
            Value::String(_) | Value::Array(_) | Value::Object(_) => false,
        }
    }
}

/// JSON Schema 2020-12 section 6.1.1 treats any finite number with a zero
/// fractional part (such as `1.0` or `1e2`) as an integer.
fn is_json_integer(number: &serde_json::Number) -> bool {
    number.is_i64()
        || number.is_u64()
        || number
            .as_f64()
            .is_some_and(|f| f.is_finite() && f.fract() == 0.0)
}

fn is_unconstrained_schema(schema: &Value) -> bool {
    matches!(schema, Value::Bool(true)) || schema.as_object().is_some_and(Map::is_empty)
}

fn is_true_only(group: &[&Value]) -> bool {
    group.len() == 1 && std::ptr::eq(group[0], &TRUE_SCHEMA)
}

#[derive(Clone, Copy)]
enum CachedMask {
    Exact(TypeMask),
    AtRoot(TypeMask),
}

#[derive(Default)]
struct MaskCache {
    entries: HashMap<*const Value, CachedMask>,
}

impl MaskCache {
    fn mask(&mut self, schema: &Value) -> TypeMask {
        self.mask_inner(schema, 0).0
    }

    fn mask_inner(&mut self, schema: &Value, depth: usize) -> (TypeMask, bool) {
        if depth >= MAX_SCHEMA_DEPTH {
            return (TypeMask::ALL, true);
        }
        let ptr = schema as *const Value;
        if let Some(&cached) = self.entries.get(&ptr) {
            match cached {
                CachedMask::Exact(mask) => return (mask, false),
                CachedMask::AtRoot(mask) if depth == 0 => return (mask, true),
                CachedMask::AtRoot(_) => {}
            }
        }
        let object = match schema {
            Value::Bool(true) => return (TypeMask::ALL, false),
            Value::Bool(false) => return (TypeMask::EMPTY, false),
            Value::Object(object) => object,
            _ => return (TypeMask::ALL, false),
        };
        let mut mask = TypeMask::ALL;
        let mut truncated = false;
        match object.get("type") {
            Some(Value::String(kind)) => mask = mask.intersect(TypeMask::from_name(kind)),
            Some(Value::Array(kinds)) => {
                let declared = kinds
                    .iter()
                    .filter_map(Value::as_str)
                    .fold(TypeMask::EMPTY, |acc, kind| {
                        acc.union(TypeMask::from_name(kind))
                    });
                mask = mask.intersect(declared);
            }
            _ => {}
        }
        if let Some(constant) = object.get("const") {
            mask = mask.intersect(TypeMask::from_value(constant));
        }
        if let Some(values) = object.get("enum").and_then(Value::as_array) {
            let declared = values
                .iter()
                .fold(TypeMask::EMPTY, |acc, v| acc.union(TypeMask::from_value(v)));
            mask = mask.intersect(declared);
        }
        if let Some(branches) = object.get("allOf").and_then(Value::as_array) {
            for branch in branches {
                let (branch_mask, branch_trunc) = self.mask_inner(branch, depth + 1);
                mask = mask.intersect(branch_mask);
                truncated |= branch_trunc;
            }
        }
        for combiner in ["anyOf", "oneOf"] {
            if let Some(branches) = object.get(combiner).and_then(Value::as_array) {
                let mut declared = TypeMask::EMPTY;
                for branch in branches {
                    let (branch_mask, branch_trunc) = self.mask_inner(branch, depth + 1);
                    declared = declared.union(branch_mask);
                    truncated |= branch_trunc;
                }
                mask = mask.intersect(declared);
            }
        }
        if mask == TypeMask::ALL {
            let mut implicit = TypeMask::EMPTY;
            if object.contains_key("properties") || object.contains_key("additionalProperties") {
                implicit = implicit.union(TypeMask::OBJECT);
            }
            if object.contains_key("items")
                || object.contains_key("prefixItems")
                || object.contains_key("additionalItems")
            {
                implicit = implicit.union(TypeMask::ARRAY);
            }
            if implicit != TypeMask::EMPTY {
                mask = implicit;
            }
        }
        if object.get("nullable").and_then(Value::as_bool) == Some(true) {
            mask = mask.union(TypeMask::NULL);
        }
        if !truncated {
            self.entries.insert(ptr, CachedMask::Exact(mask));
        } else if depth == 0 {
            self.entries.insert(ptr, CachedMask::AtRoot(mask));
        }
        (mask, truncated)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ContainerKind {
    Object,
    Array,
}

impl ContainerKind {
    const fn type_bit(self) -> TypeMask {
        match self {
            Self::Object => TypeMask::OBJECT,
            Self::Array => TypeMask::ARRAY,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CollectOutcome {
    Ok,
    Forbidden,
    Truncated,
}

fn normalize_group(mut group: Vec<&Value>) -> Vec<&Value> {
    group.sort_unstable_by_key(|v| *v as *const Value as usize);
    group.dedup_by_key(|v| *v as *const Value as usize);
    if group.len() > 1 {
        group.retain(|&v| !std::ptr::eq(v, &TRUE_SCHEMA));
    }
    group
}

struct GroupSet<'a> {
    groups: Vec<Vec<&'a Value>>,
    seen: HashSet<Vec<*const Value>>,
    total_pointers: usize,
}

impl<'a> GroupSet<'a> {
    fn new() -> Self {
        Self {
            groups: Vec::new(),
            seen: HashSet::new(),
            total_pointers: 0,
        }
    }

    /// Inserts a normalized conjunction group. Returns `false` if work, branch,
    /// or pointer budgets are exceeded.
    fn push(&mut self, group: Vec<&'a Value>, budget: &mut usize) -> bool {
        if !consume_work(budget, group.len().max(1)) {
            return false;
        }
        let group = normalize_group(group);
        let key: Vec<*const Value> = group.iter().map(|&v| v as *const Value).collect();
        if self.seen.contains(&key) {
            return true;
        }
        let next_pointers = self.total_pointers.saturating_add(group.len());
        if self.groups.len() >= MAX_SCHEMA_BRANCHES || next_pointers > MAX_SCHEMA_GROUP_POINTERS {
            return false;
        }
        self.total_pointers = next_pointers;
        self.seen.insert(key);
        self.groups.push(group);
        true
    }
}

fn collect_all_of<'a, F>(
    object: &'a Map<String, Value>,
    extract: &F,
    base: &mut Vec<&'a Value>,
    union_sets: &mut Vec<(&'a [Value], usize)>,
    saw_object_constraint: &mut bool,
    budget: &mut usize,
    depth: usize,
) -> CollectOutcome
where
    F: Fn(&'a Map<String, Value>) -> Option<&'a Value>,
{
    if depth >= MAX_SCHEMA_DEPTH || !consume_work(budget, 1) {
        return CollectOutcome::Truncated;
    }
    if object.contains_key("properties")
        || object.contains_key("required")
        || object.contains_key("const")
        || object.contains_key("enum")
    {
        *saw_object_constraint = true;
    }
    if let Some(child) = extract(object) {
        if child.as_bool() == Some(false) {
            return CollectOutcome::Forbidden;
        }
        if is_unconstrained_schema(child) {
            base.push(&TRUE_SCHEMA);
        } else if child.is_object() {
            base.push(child);
        }
        if base.len() > MAX_SCHEMA_GROUP_POINTERS {
            return CollectOutcome::Truncated;
        }
    }
    for combiner in ["anyOf", "oneOf"] {
        if let Some(branches) = object.get(combiner).and_then(Value::as_array)
            && !branches.is_empty()
        {
            union_sets.push((branches.as_slice(), depth + 1));
        }
    }
    if let Some(branches) = object.get("allOf").and_then(Value::as_array) {
        for branch in branches {
            if branch.as_bool() == Some(false) {
                return CollectOutcome::Forbidden;
            }
            if let Some(branch_obj) = branch.as_object() {
                match collect_all_of(
                    branch_obj,
                    extract,
                    base,
                    union_sets,
                    saw_object_constraint,
                    budget,
                    depth + 1,
                ) {
                    CollectOutcome::Ok => {}
                    other => return other,
                }
            } else if !consume_work(budget, 1) {
                return CollectOutcome::Truncated;
            }
        }
    }
    CollectOutcome::Ok
}

/// Returns `false` if depth, branch, pointer, or work limits were exceeded so
/// the caller can fail open to unconstrained parsing.
fn collect_group_children<'a, F>(
    masks: &mut MaskCache,
    group: &[&'a Value],
    kind: ContainerKind,
    extract: &F,
    out: &mut GroupSet<'a>,
    budget: &mut usize,
    depth: usize,
) -> bool
where
    F: Fn(&'a Map<String, Value>) -> Option<&'a Value>,
{
    if depth >= MAX_SCHEMA_DEPTH || !consume_work(budget, group.len().max(1)) {
        return false;
    }
    for &schema in group {
        if !masks.mask(schema).contains(kind.type_bit()) {
            return true;
        }
    }
    let mut base = Vec::new();
    let mut union_sets = Vec::new();
    let mut saw_object_constraint = false;
    for &schema in group {
        if let Some(object) = schema.as_object() {
            match collect_all_of(
                object,
                extract,
                &mut base,
                &mut union_sets,
                &mut saw_object_constraint,
                budget,
                depth,
            ) {
                CollectOutcome::Ok => {}
                CollectOutcome::Forbidden => return true,
                CollectOutcome::Truncated => return false,
            }
        }
    }
    if union_sets.is_empty() {
        if kind == ContainerKind::Object && base.is_empty() && !saw_object_constraint {
            return out.push(vec![&TRUE_SCHEMA], budget);
        }
        return out.push(base, budget);
    }
    if !consume_work(budget, base.len().max(1)) {
        return false;
    }
    let base = normalize_group(base);
    let mut union_groups: Option<GroupSet<'a>> = None;
    for (branches, child_depth) in union_sets {
        let mut resolved = GroupSet::new();
        for branch in branches {
            if !collect_group_children(
                masks,
                &[branch],
                kind,
                extract,
                &mut resolved,
                budget,
                child_depth,
            ) {
                return false;
            }
        }
        if resolved.groups.is_empty() {
            return true;
        }
        union_groups = Some(match union_groups {
            None => resolved,
            Some(existing_groups) => {
                let mut next = GroupSet::new();
                for existing in &existing_groups.groups {
                    for addition in &resolved.groups {
                        let mut combined = Vec::with_capacity(existing.len() + addition.len());
                        combined.extend_from_slice(existing);
                        combined.extend_from_slice(addition);
                        if !next.push(combined, budget) {
                            return false;
                        }
                    }
                }
                next
            }
        });
    }
    if let Some(union_groups) = union_groups {
        for mut resolved_group in union_groups.groups {
            if !base.is_empty() {
                resolved_group.reserve(base.len());
                resolved_group.extend_from_slice(&base);
            }
            if !out.push(resolved_group, budget) {
                return false;
            }
        }
    }
    true
}

fn collect_declared_keys<'a>(
    masks: &mut MaskCache,
    schema: &'a Value,
    keys: &mut HashSet<&'a str>,
    visited: &mut HashMap<*const Value, usize>,
    budget: &mut usize,
    depth: usize,
) -> bool {
    if depth >= MAX_SCHEMA_DEPTH {
        return false;
    }
    let ptr = schema as *const Value;
    if visited.get(&ptr).is_some_and(|&prev| prev <= depth) {
        return true;
    }
    if !consume_work(budget, 1) {
        return false;
    }
    visited.insert(ptr, depth);
    if !masks.mask(schema).contains(TypeMask::OBJECT) {
        return true;
    }
    let Some(object) = schema.as_object() else {
        return true;
    };
    if let Some(props) = object.get("properties").and_then(Value::as_object) {
        if !consume_work(budget, props.len()) {
            return false;
        }
        for key in props.keys() {
            keys.insert(key.as_str());
        }
    }
    for combiner in ["allOf", "anyOf", "oneOf"] {
        if let Some(branches) = object.get(combiner).and_then(Value::as_array) {
            for branch in branches {
                if !collect_declared_keys(masks, branch, keys, visited, budget, depth + 1) {
                    return false;
                }
            }
        }
    }
    true
}

fn collect_max_tuple_len(
    masks: &mut MaskCache,
    schema: &Value,
    max_len: &mut usize,
    visited: &mut HashMap<*const Value, usize>,
    budget: &mut usize,
    depth: usize,
) -> bool {
    if depth >= MAX_SCHEMA_DEPTH {
        return false;
    }
    let ptr = schema as *const Value;
    if visited.get(&ptr).is_some_and(|&prev| prev <= depth) {
        return true;
    }
    if !consume_work(budget, 1) {
        return false;
    }
    visited.insert(ptr, depth);
    if !masks.mask(schema).contains(TypeMask::ARRAY) {
        return true;
    }
    let Some(object) = schema.as_object() else {
        return true;
    };
    if let Some(prefix) = object.get("prefixItems").and_then(Value::as_array) {
        *max_len = (*max_len).max(prefix.len());
    }
    if let Some(tuple) = object.get("items").and_then(Value::as_array) {
        *max_len = (*max_len).max(tuple.len());
    }
    for combiner in ["allOf", "anyOf", "oneOf"] {
        if let Some(branches) = object.get(combiner).and_then(Value::as_array) {
            for branch in branches {
                if !collect_max_tuple_len(masks, branch, max_len, visited, budget, depth + 1) {
                    return false;
                }
            }
        }
    }
    true
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct SchemaId(usize);

impl SchemaId {
    const UNCONSTRAINED: Self = Self(0);
}

enum CachedPlan<T> {
    Ready(T),
    Unconstrained,
}

struct ObjectPlan<'a> {
    declared_keys: HashSet<&'a str>,
    properties: HashMap<&'a str, SchemaId>,
    additional: Option<SchemaId>,
}

struct ArrayPlan {
    max_tuple_len: usize,
    prefix: HashMap<usize, SchemaId>,
    tail: Option<SchemaId>,
}

struct SchemaState<'a> {
    groups: Vec<Vec<&'a Value>>,
    literal_mask: Option<TypeMask>,
    object_plan: Option<CachedPlan<ObjectPlan<'a>>>,
    array_plan: Option<CachedPlan<ArrayPlan>>,
}

struct SchemaResolver<'a> {
    masks: MaskCache,
    states: Vec<SchemaState<'a>>,
    state_ids: HashMap<Vec<Vec<*const Value>>, SchemaId>,
    stored_pointers: usize,
    work_remaining: usize,
}

impl<'a> SchemaResolver<'a> {
    fn new(root: Option<&'a Value>) -> (Self, SchemaId) {
        let mut resolver = Self {
            masks: MaskCache::default(),
            states: vec![SchemaState {
                groups: Vec::new(),
                literal_mask: Some(TypeMask::ALL),
                object_plan: None,
                array_plan: None,
            }],
            state_ids: HashMap::new(),
            stored_pointers: 0,
            work_remaining: MAX_RESOLVER_WORK,
        };
        let root_id = match root {
            Some(schema) if !is_unconstrained_schema(schema) => {
                resolver.intern_groups(vec![vec![schema]])
            }
            _ => SchemaId::UNCONSTRAINED,
        };
        (resolver, root_id)
    }

    fn intern_groups(&mut self, groups: Vec<Vec<&'a Value>>) -> SchemaId {
        if groups.is_empty() {
            return SchemaId::UNCONSTRAINED;
        }
        let mut key: Vec<Vec<*const Value>> = groups
            .iter()
            .map(|g| g.iter().map(|&v| v as *const Value).collect())
            .collect();
        key.sort_unstable();
        if let Some(&id) = self.state_ids.get(&key) {
            return id;
        }
        let pointers: usize = groups.iter().map(|g| g.len().max(1)).sum();
        let next_stored = self.stored_pointers.saturating_add(pointers);
        if next_stored > MAX_RESOLVER_POINTERS {
            return SchemaId::UNCONSTRAINED;
        }
        self.stored_pointers = next_stored;
        let id = SchemaId(self.states.len());
        self.states.push(SchemaState {
            groups,
            literal_mask: None,
            object_plan: None,
            array_plan: None,
        });
        self.state_ids.insert(key, id);
        id
    }

    fn literal_mask(&mut self, id: SchemaId) -> TypeMask {
        if let Some(mask) = self.states[id.0].literal_mask {
            return mask;
        }
        let groups = &self.states[id.0].groups;
        let mask = if groups.is_empty() {
            TypeMask::ALL
        } else {
            let mut allowed = TypeMask::EMPTY;
            for group in groups {
                let group_mask = group.iter().fold(TypeMask::ALL, |acc, schema| {
                    acc.intersect(self.masks.mask(schema))
                });
                allowed = allowed.union(group_mask);
            }
            allowed
        };
        self.states[id.0].literal_mask = Some(mask);
        mask
    }

    fn resolve_child_schemas<F>(
        &mut self,
        id: SchemaId,
        kind: ContainerKind,
        extract: F,
    ) -> SchemaId
    where
        F: Fn(&'a Map<String, Value>) -> Option<&'a Value>,
    {
        if id == SchemaId::UNCONSTRAINED || self.work_remaining == 0 {
            return SchemaId::UNCONSTRAINED;
        }
        let mut out = GroupSet::new();
        for group in &self.states[id.0].groups {
            if !collect_group_children(
                &mut self.masks,
                group,
                kind,
                &extract,
                &mut out,
                &mut self.work_remaining,
                0,
            ) {
                return SchemaId::UNCONSTRAINED;
            }
        }
        let mut groups = out.groups;
        match kind {
            ContainerKind::Array => {
                if groups.is_empty() || groups.iter().any(|g| g.is_empty() || is_true_only(g)) {
                    return SchemaId::UNCONSTRAINED;
                }
            }
            ContainerKind::Object => {
                // Compatible branches with no property constraint keep `allOf`
                // base constraints during combination; dropping still-empty
                // groups here preserves typing for union-of-models schemas.
                groups.retain(|g| !g.is_empty());
                if groups.is_empty() || groups.iter().any(|g| is_true_only(g)) {
                    return SchemaId::UNCONSTRAINED;
                }
            }
        }
        self.intern_groups(groups)
    }

    fn ensure_object_plan(&mut self, id: SchemaId) {
        if self.states[id.0].object_plan.is_some() {
            return;
        }
        if self.work_remaining == 0 {
            self.states[id.0].object_plan = Some(CachedPlan::Unconstrained);
            return;
        }
        let mut declared_keys = HashSet::new();
        let mut visited = HashMap::new();
        for group in &self.states[id.0].groups {
            for &schema in group {
                if !collect_declared_keys(
                    &mut self.masks,
                    schema,
                    &mut declared_keys,
                    &mut visited,
                    &mut self.work_remaining,
                    0,
                ) {
                    self.states[id.0].object_plan = Some(CachedPlan::Unconstrained);
                    return;
                }
            }
        }
        self.states[id.0].object_plan = Some(CachedPlan::Ready(ObjectPlan {
            declared_keys,
            properties: HashMap::new(),
            additional: None,
        }));
    }

    fn property_schema(&mut self, id: SchemaId, key: &str) -> SchemaId {
        if id == SchemaId::UNCONSTRAINED {
            return SchemaId::UNCONSTRAINED;
        }
        self.ensure_object_plan(id);
        let declared_key = match self.states[id.0].object_plan.as_ref().unwrap() {
            CachedPlan::Unconstrained => return SchemaId::UNCONSTRAINED,
            CachedPlan::Ready(plan) => plan.declared_keys.get(key).copied(),
        };
        if let Some(declared_key) = declared_key {
            if let CachedPlan::Ready(plan) = self.states[id.0].object_plan.as_ref().unwrap()
                && let Some(&cached) = plan.properties.get(declared_key)
            {
                return cached;
            }
            if self.work_remaining == 0 {
                return SchemaId::UNCONSTRAINED;
            }
            let resolved = self.resolve_child_schemas(id, ContainerKind::Object, |object| {
                object
                    .get("properties")
                    .and_then(|p| p.get(declared_key))
                    .or_else(|| object.get("additionalProperties"))
            });
            if let CachedPlan::Ready(plan) = self.states[id.0].object_plan.as_mut().unwrap() {
                plan.properties.insert(declared_key, resolved);
            }
            resolved
        } else {
            if let CachedPlan::Ready(plan) = self.states[id.0].object_plan.as_ref().unwrap()
                && let Some(cached) = plan.additional
            {
                return cached;
            }
            if self.work_remaining == 0 {
                return SchemaId::UNCONSTRAINED;
            }
            let resolved = self.resolve_child_schemas(id, ContainerKind::Object, |object| {
                object.get("additionalProperties")
            });
            if let CachedPlan::Ready(plan) = self.states[id.0].object_plan.as_mut().unwrap() {
                plan.additional = Some(resolved);
            }
            resolved
        }
    }

    fn ensure_array_plan(&mut self, id: SchemaId) {
        if self.states[id.0].array_plan.is_some() {
            return;
        }
        if self.work_remaining == 0 {
            self.states[id.0].array_plan = Some(CachedPlan::Unconstrained);
            return;
        }
        let mut max_tuple_len = 0;
        let mut visited = HashMap::new();
        for group in &self.states[id.0].groups {
            for &schema in group {
                if !collect_max_tuple_len(
                    &mut self.masks,
                    schema,
                    &mut max_tuple_len,
                    &mut visited,
                    &mut self.work_remaining,
                    0,
                ) {
                    self.states[id.0].array_plan = Some(CachedPlan::Unconstrained);
                    return;
                }
            }
        }
        self.states[id.0].array_plan = Some(CachedPlan::Ready(ArrayPlan {
            max_tuple_len,
            prefix: HashMap::new(),
            tail: None,
        }));
    }

    fn item_schema(&mut self, id: SchemaId, index: usize) -> SchemaId {
        if id == SchemaId::UNCONSTRAINED {
            return SchemaId::UNCONSTRAINED;
        }
        self.ensure_array_plan(id);
        let max_tuple_len = match self.states[id.0].array_plan.as_ref().unwrap() {
            CachedPlan::Unconstrained => return SchemaId::UNCONSTRAINED,
            CachedPlan::Ready(plan) => plan.max_tuple_len,
        };
        if index >= max_tuple_len {
            if let CachedPlan::Ready(plan) = self.states[id.0].array_plan.as_ref().unwrap()
                && let Some(cached) = plan.tail
            {
                return cached;
            }
            if self.work_remaining == 0 {
                return SchemaId::UNCONSTRAINED;
            }
            let resolved = self.resolve_child_schemas(id, ContainerKind::Array, |object| {
                let items = object.get("items")?;
                if items.is_array() {
                    object.get("additionalItems")
                } else {
                    Some(items)
                }
            });
            if let CachedPlan::Ready(plan) = self.states[id.0].array_plan.as_mut().unwrap() {
                plan.tail = Some(resolved);
            }
            resolved
        } else {
            if let CachedPlan::Ready(plan) = self.states[id.0].array_plan.as_ref().unwrap()
                && let Some(&cached) = plan.prefix.get(&index)
            {
                return cached;
            }
            if self.work_remaining == 0 {
                return SchemaId::UNCONSTRAINED;
            }
            let resolved = self.resolve_child_schemas(id, ContainerKind::Array, |object| {
                if let Some(prefix) = object.get("prefixItems").and_then(Value::as_array)
                    && index < prefix.len()
                {
                    return Some(&prefix[index]);
                }
                let items = object.get("items")?;
                if let Some(tuple) = items.as_array() {
                    tuple.get(index).or_else(|| object.get("additionalItems"))
                } else {
                    Some(items)
                }
            });
            if let CachedPlan::Ready(plan) = self.states[id.0].array_plan.as_mut().unwrap() {
                plan.prefix.insert(index, resolved);
            }
            resolved
        }
    }
}

fn parse_bare_literal(raw: &str, resolver: &mut SchemaResolver<'_>, schema: SchemaId) -> Value {
    let parsed = serde_json::from_str::<Value>(raw)
        .ok()
        .filter(|value| !value.is_object() && !value.is_array());
    let Some(parsed) = parsed else {
        return Value::String(raw.into());
    };
    let allowed = resolver.literal_mask(schema);
    if allowed == TypeMask::ALL
        || !allowed.contains(TypeMask::STRING)
        || allowed.matches_scalar(&parsed)
    {
        parsed
    } else {
        Value::String(raw.into())
    }
}

enum ParseError {
    UnterminatedQuote,
    Other(crate::Error),
}

impl From<&str> for ParseError {
    fn from(message: &str) -> Self {
        Self::Other(message.into())
    }
}

fn quoted<'a>(text: &mut &'a str) -> Option<std::result::Result<&'a str, ParseError>> {
    let current: &'a str = text;
    let body = current.strip_prefix(QUOTE)?;
    Some(match body.split_once(QUOTE) {
        Some((value, rest)) => {
            *text = rest;
            Ok(value)
        }
        None => Err(ParseError::UnterminatedQuote),
    })
}

fn value(
    text: &mut &str,
    resolver: &mut SchemaResolver<'_>,
    schema: SchemaId,
    depth: usize,
) -> std::result::Result<Value, ParseError> {
    if depth > MAX_VALUE_DEPTH {
        return Err("tool call arguments exceed the nesting bound".into());
    }
    *text = text.trim_start();
    if let Some(string) = quoted(text) {
        return Ok(Value::String(string?.into()));
    }
    let current = *text;
    let close = if let Some(rest) = current.strip_prefix('{') {
        *text = rest;
        '}'
    } else if let Some(rest) = current.strip_prefix('[') {
        *text = rest;
        ']'
    } else {
        let end = current.find([',', '}', ']']).unwrap_or(current.len());
        let raw = current[..end].trim();
        *text = &current[end..];
        if raw.is_empty() {
            return Err("tool call argument is empty".into());
        }
        return Ok(parse_bare_literal(raw, resolver, schema));
    };
    let mut fields = Map::new();
    let mut items = Vec::new();
    loop {
        *text = text.trim_start();
        if let Some(rest) = text.strip_prefix(close) {
            *text = rest;
            break;
        }
        if !(fields.is_empty() && items.is_empty()) {
            *text = text
                .strip_prefix(',')
                .ok_or("tool call arguments require comma separators")?
                .trim_start();
        }
        if close == ']' {
            let child = resolver.item_schema(schema, items.len());
            items.push(value(text, resolver, child, depth + 1)?);
            continue;
        }
        let key = match quoted(text) {
            Some(key) => key?.to_owned(),
            None => {
                let current = *text;
                let (key, _) = current
                    .split_once(':')
                    .ok_or("tool call argument requires a key")?;
                if key.contains([',', '{', '}', '[', ']']) {
                    return Err("tool call argument requires a key".into());
                }
                *text = &current[key.len()..];
                key.trim().to_owned()
            }
        };
        *text = text
            .trim_start()
            .strip_prefix(':')
            .ok_or("tool call argument requires a key separator")?;
        if key.is_empty() {
            return Err("tool call argument key is empty".into());
        }
        let property = resolver.property_schema(schema, &key);
        let parsed = value(text, resolver, property, depth + 1)?;
        fields.insert(key, parsed);
    }
    Ok(if close == ']' {
        Value::Array(items)
    } else {
        Value::Object(fields)
    })
}

pub struct GemmaCall;
impl GemmaCall {
    fn parse_body(body: &str, tools: &[Value], eos: bool) -> Result<Candidate> {
        let body = body.trim_start();
        let call = body
            .strip_prefix("call:")
            .or_else(|| body.strip_prefix(':'))
            .ok_or("tool call requires a call: prefix")?;
        let (name, _) = call
            .split_once('{')
            .ok_or("tool call requires brace-delimited arguments")?;
        let mut rest = &call[name.len()..];
        let name = name.trim();
        if name.is_empty() {
            return Err("tool function name is empty".into());
        }
        let function = tools
            .iter()
            .filter_map(|tool| tool.get("function"))
            .find(|function| function.get("name").and_then(Value::as_str) == Some(name));
        if eos && function.is_some_and(|f| f["strict"].as_bool() == Some(true)) {
            return Err("incomplete strict Gemma call tool call".into());
        }
        let (mut resolver, root_schema) =
            SchemaResolver::new(function.and_then(|function| function.get("parameters")));
        let arguments = match value(&mut rest, &mut resolver, root_schema, 0) {
            Ok(arguments) => arguments,
            Err(ParseError::UnterminatedQuote) => return Ok(Candidate::IncompleteValue),
            Err(ParseError::Other(error)) => return Err(error),
        };
        if !rest.trim().is_empty() {
            return Err("unexpected content after tool call arguments".into());
        }
        Ok(Candidate::Complete(vec![(
            name.to_owned(),
            arguments.to_string(),
        )]))
    }
}
impl super::tagged::ToolDialect for GemmaCall {
    const NAME: &'static str = "Gemma call";
    const TRIM_NEWLINES: bool = false;
    const OPEN: &'static str = "<|tool_call>";
    const CLOSE: &'static str = "<tool_call|>";

    fn parse(body: &str, tools: &[Value]) -> Result<Vec<(String, String)>> {
        match Self::parse_body(body, tools, false)? {
            Candidate::Complete(calls) => Ok(calls),
            Candidate::IncompleteValue => Err("unterminated tool call string".into()),
            Candidate::InJsonString => Err("incomplete JSON argument".into()),
        }
    }
    fn parse_candidate(body: &str, tools: &[Value]) -> Result<Candidate> {
        Self::parse_body(body, tools, false)
    }
    fn scan_value_end(tail: &str) -> std::result::Result<usize, usize> {
        match tail.find(QUOTE) {
            Some(at) => Ok(at + QUOTE.len()),
            None => Err(tail.len() - super::tagged::partial_marker(tail, &[QUOTE])),
        }
    }
    fn parse_eos(body: &str, tools: &[Value]) -> Result<Vec<(String, String)>> {
        match Self::parse_body(body, tools, true)? {
            Candidate::Complete(calls) => Ok(calls),
            Candidate::IncompleteValue => Err("unterminated tool call string".into()),
            Candidate::InJsonString => Err("incomplete JSON argument".into()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::output::tagged::ToolDialect;
    use serde_json::json;

    fn parse(body: &str, tools: &[Value]) -> Result<(String, Value)> {
        let (name, arguments) = GemmaCall::parse(body, tools)?.remove(0);
        Ok((name, serde_json::from_str(&arguments).unwrap()))
    }

    #[test]
    fn nested_values_follow_the_template_argument_syntax() {
        let body = "call:plan{a:<|\"|>x, {y}: [z]<|\"|>,b:3,c:2.50,d:true,e:null,\
                    f:[1,<|\"|>two<|\"|>,{g:[]}],h:{<|\"|>quoted key<|\"|>:-1e3},i:{}}";
        assert_eq!(
            parse(body, &[]).unwrap(),
            (
                "plan".into(),
                json!({"a":"x, {y}: [z]","b":3,"c":2.5,"d":true,"e":null,
                       "f":[1,"two",{"g":[]}],"h":{"quoted key":-1e3},"i":{}})
            )
        );
    }

    #[test]
    fn declared_string_schemas_keep_bare_literals_as_text() {
        let tools = [json!({"function":{"name":"lookup","parameters":{"properties":{
            "zip":{"type":"string"},"n":{"type":"integer"},
            "tags":{"type":"array","items":{"type":"string"}}}}}})];
        let body = "call:lookup{zip:02139,n:7,tags:[1,true],word:bare text}";
        assert_eq!(
            parse(body, &tools).unwrap().1,
            json!({"zip":"02139","n":7,"tags":["1","true"],"word":"bare text"})
        );
        let (name, args) = parse("call:missing{zip:02139,n:7}", &tools).unwrap();
        assert_eq!((name.as_str(), args), ("missing", json!({"zip":"02139","n":7})));
    }

    #[test]
    fn bare_openers_and_empty_arguments() {
        assert_eq!(parse("\n:lookup{}", &[]).unwrap(), ("lookup".into(), json!({})));
        assert_eq!(parse("call:lookup{ }", &[]).unwrap(), ("lookup".into(), json!({})));
    }

    #[test]
    fn malformed_calls_are_rejected() {
        for body in [
            "lookup{}",
            "call:{}",
            "call:lookup",
            "call:lookup{a:1",
            "call:lookup{a:<|\"|>open}",
            "call:lookup{a:<|\"|>x<|\"|> b:2}",
            "call:lookup{a:}",
            "call:lookup{:1}",
            "call:lookup{a}",
            "call:lookup{a,b:1}",
            "call:lookup{}trailing",
        ] {
            assert!(GemmaCall::parse(body, &[]).is_err(), "{body}");
        }
        let nested = format!("call:lookup{{a:{}{}}}", "[".repeat(130), "]".repeat(130));
        assert!(GemmaCall::parse(&nested, &[]).is_err());
    }

    #[test]
    fn unclosed_gemma_calls_recover_balanced_braces_at_eos_and_reject_incomplete() {
        use crate::output::{
            Input, ModelOutput, Termination,
            tagged::{OutputConfig, OutputStart, TaggedOutput},
        };
        use crate::server::output::Accumulator;

        let tools = vec![json!({"function":{"name":"lookup","parameters":{"properties":{
            "n":{"type":"integer"},"q":{"type":"string"}
        }}}})];
        for (text, expected_calls) in [
            (
                "<|tool_call>call:lookup{n:3,q:<|\"|>a,b<|\"|>}",
                vec![("lookup", json!({"n":3,"q":"a,b"}))],
            ),
            (
                "<|tool_call>call:lookup{}\n",
                vec![("lookup", json!({}))],
            ),
            (
                "<|tool_call>:lookup{n:1}",
                vec![("lookup", json!({"n":1}))],
            ),
            (
                "<|tool_call>call:lookup{n:1}<tool_call|><|tool_call>call:other{q:<|\"|>café<|\"|>}",
                vec![
                    ("lookup", json!({"n":1})),
                    ("other", json!({"q":"café"})),
                ],
            ),
        ] {
            for split in text.char_indices().map(|(at, _)| at).chain([text.len()]) {
                let mut parser = TaggedOutput::<GemmaCall>::new(OutputConfig {
                    structured: false,
                    start: OutputStart::Content,
                    tools: tools.clone(),
                });
                let mut output = Accumulator::new("gemma-eos".into());
                for part in [&text[..split], &text[split..]] {
                    output
                        .apply(parser.push(Input::Text(part)).unwrap())
                        .unwrap();
                }
                output
                    .apply(parser.finish(Termination::Eos).unwrap())
                    .unwrap();
                output.finish().unwrap();
                let calls = output.message()["tool_calls"].as_array().unwrap().clone();
                assert_eq!(calls.len(), expected_calls.len(), "{text:?} split {split}");
                for ((name, expected_args), call) in expected_calls.iter().zip(calls.iter()) {
                    assert_eq!(call["function"]["name"], *name, "{text:?} split {split}");
                    let args: Value =
                        serde_json::from_str(call["function"]["arguments"].as_str().unwrap())
                            .unwrap();
                    assert_eq!(&args, expected_args, "{text:?} split {split}");
                }
            }
        }
        for invalid in [
            "<|tool_call>",
            "<|tool_call>call:lookup",
            "<|tool_call>call:lookup{n:3",
            "<|tool_call>call:lookup{q:<|\"|>open}",
            "<|tool_call>call:lookup{n:3}<tool_call",
            "<|tool_call>call:lookup{n:3}trailing",
            "<|tool_call>call:lookup{n:1}<|tool_call>call:lookup{n:2}",
        ] {
            let mut parser = TaggedOutput::<GemmaCall>::new(OutputConfig {
                structured: false,
                start: OutputStart::Content,
                tools: tools.clone(),
            });
            parser.push(Input::Text(invalid)).unwrap();
            assert!(parser.finish(Termination::Eos).is_err(), "{invalid:?}");
        }
        // Strict tool rejects omitted `<tool_call|>` at EOS.
        let mut strict_parser = TaggedOutput::<GemmaCall>::new(OutputConfig {
            structured: false,
            start: OutputStart::Content,
            tools: vec![json!({"function":{"name":"lookup","strict":true,"parameters":{
                "type":"object","additionalProperties":false,"required":["n"],
                "properties":{"n":{"type":"integer"}}
            }}})],
        });
        strict_parser
            .push(Input::Text("<|tool_call>call:lookup{n:3}"))
            .unwrap();
        assert!(strict_parser.finish(Termination::Eos).is_err());

        // Non-EOS termination causes always omit unclosed calls.
        for cause in [
            Termination::OutputLimit,
            Termination::UserStop,
            Termination::Cancelled,
            Termination::ExecutionError,
        ] {
            let mut parser = TaggedOutput::<GemmaCall>::new(OutputConfig {
                structured: false,
                start: OutputStart::Content,
                tools: tools.clone(),
            });
            parser
                .push(Input::Text("<|tool_call>call:lookup{n:3}"))
                .unwrap();
            assert!(parser.finish(cause).unwrap().is_empty(), "{cause:?}");
        }
    }

    #[test]
    fn literal_closing_tool_tag_inside_quoted_string_parses_across_splits() {
        use crate::output::{
            Input, ModelOutput, Termination,
            tagged::{OutputConfig, OutputStart, TaggedOutput},
        };
        use crate::server::output::Accumulator;

        let tools = vec![json!({"function":{"name":"lookup","parameters":{"properties":{
            "q":{"type":"string"},"items":{"type":"array","items":{"type":"string"}}
        }}}})];
        let text = "<|tool_call>call:lookup{q:<|\"|>grep <tool_call|> pattern<|\"|>,items:[<|\"|>a<tool_call|>b<|\"|>]}<tool_call|>";
        for split in text.char_indices().map(|(at, _)| at).chain([text.len()]) {
            let mut parser = TaggedOutput::<GemmaCall>::new(OutputConfig {
                structured: false,
                start: OutputStart::Content,
                tools: tools.clone(),
            });
            let mut output = Accumulator::new("gemma-literal-close".into());
            for part in [&text[..split], &text[split..]] {
                output
                    .apply(parser.push(Input::Text(part)).unwrap())
                    .unwrap();
            }
            output
                .apply(parser.finish(Termination::Eos).unwrap())
                .unwrap();
            output.finish().unwrap();
            let calls = output.message()["tool_calls"].as_array().unwrap().clone();
            assert_eq!(calls.len(), 1, "split {split}");
            let args: Value =
                serde_json::from_str(calls[0]["function"]["arguments"].as_str().unwrap()).unwrap();
            assert_eq!(
                args,
                json!({"q": "grep <tool_call|> pattern", "items": ["a<tool_call|>b"]}),
                "split {split}"
            );
        }

        // Single-character streaming also preserves literal `<tool_call|>`.
        let mut parser = TaggedOutput::<GemmaCall>::new(OutputConfig {
            structured: false,
            start: OutputStart::Content,
            tools: tools.clone(),
        });
        let mut output = Accumulator::new("gemma-char-by-char".into());
        let mut char_buf = [0u8; 4];
        for ch in text.chars() {
            let s = ch.encode_utf8(&mut char_buf);
            output.apply(parser.push(Input::Text(s)).unwrap()).unwrap();
        }
        output
            .apply(parser.finish(Termination::Eos).unwrap())
            .unwrap();
        output.finish().unwrap();
        let args: Value = serde_json::from_str(
            output.message()["tool_calls"][0]["function"]["arguments"]
                .as_str()
                .unwrap(),
        )
        .unwrap();
        assert_eq!(
            args,
            json!({"q": "grep <tool_call|> pattern", "items": ["a<tool_call|>b"]})
        );

        // Unterminated `<|"|>` string followed by `<tool_call|>` and EOS still fails.
        let mut parser = TaggedOutput::<GemmaCall>::new(OutputConfig {
            structured: false,
            start: OutputStart::Content,
            tools: tools.clone(),
        });
        let pushed = parser.push(Input::Text(
            "<|tool_call>call:lookup{q:<|\"|>unfinished<tool_call|>",
        ));
        assert!(pushed.is_err() || parser.finish(Termination::Eos).is_err());

        // Many literal `<tool_call|>` markers inside one `<|"|>` string scan linearly.
        let repeated = "<tool_call|>".repeat(40_000);
        let large = format!("<|tool_call>call:lookup{{q:<|\"|>{repeated}<|\"|>}}<tool_call|>");
        let mut parser = TaggedOutput::<GemmaCall>::new(OutputConfig {
            structured: false,
            start: OutputStart::Content,
            tools,
        });
        let mut output = Accumulator::new("gemma-linear".into());
        for chunk in large.as_bytes().chunks(4096) {
            let s = std::str::from_utf8(chunk).unwrap();
            output.apply(parser.push(Input::Text(s)).unwrap()).unwrap();
        }
        output
            .apply(parser.finish(Termination::Eos).unwrap())
            .unwrap();
        output.finish().unwrap();
        let args: Value = serde_json::from_str(
            output.message()["tool_calls"][0]["function"]["arguments"]
                .as_str()
                .unwrap(),
        )
        .unwrap();
        assert_eq!(args["q"].as_str().unwrap(), repeated);
    }

    #[test]
    fn union_and_nullable_schemas_type_bare_literals_and_containers() {
        let tools = [json!({
            "function": {
                "name": "search",
                "parameters": {
                    "type": "object",
                    "additionalProperties": false,
                    "properties": {
                        "opt_str": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                        "type_list": {"type": ["string", "null"]},
                        "one_of_str": {"oneOf": [{"type": "string"}, {"type": "null"}]},
                        "nullable_true": {"type": "string", "nullable": true},
                        "nullable_false": {"type": "string", "nullable": false},
                        "only_null": {"type": ["null"]},
                        "enum_str": {"enum": ["true", "123"]},
                        "const_str": {"const": "123"},
                        "str_or_int": {"anyOf": [{"type": "string"}, {"type": "integer"}]},
                        "all_of_narrow_str": {"allOf": [{"type": ["string", "integer"]}, {"type": "string"}]},
                        "all_of_narrow_nonnull": {"allOf": [{"type": ["string", "null"]}, {"type": "string"}]},
                        "all_of_narrow_int": {"allOf": [{"type": ["string", "number"]}, {"type": ["string", "integer"]}]},
                        "opt_list": {
                            "anyOf": [
                                {"type": "array", "items": {"type": "string"}},
                                {"type": "null"}
                            ]
                        },
                        "opt_nullable_list": {
                            "anyOf": [
                                {"type": "array", "items": {"anyOf": [{"type": "string"}, {"type": "null"}]}},
                                {"type": "null"}
                            ]
                        },
                        "opt_tuple_2020": {
                            "oneOf": [
                                {
                                    "type": "array",
                                    "prefixItems": [{"type": "string"}, {"type": "integer"}],
                                    "items": {"type": "string"}
                                },
                                {"type": "null"}
                            ]
                        },
                        "opt_tuple_draft07": {
                            "anyOf": [
                                {
                                    "type": "array",
                                    "items": [{"type": "string"}, {"type": "integer"}],
                                    "additionalItems": {"type": "string"}
                                },
                                {"type": "null"}
                            ]
                        },
                        "opt_dict": {
                            "anyOf": [
                                {
                                    "type": "object",
                                    "additionalProperties": {"anyOf": [{"type": "string"}, {"type": "null"}]}
                                },
                                {"type": "null"}
                            ]
                        },
                        "all_of_prop_and_extra": {
                            "allOf": [
                                {"properties": {"k": {"type": ["string", "integer"]}}},
                                {"additionalProperties": {"type": "string"}}
                            ]
                        },
                        "all_of_prefix_and_items": {
                            "allOf": [
                                {"prefixItems": [{"type": ["string", "integer"]}]},
                                {"items": {"type": "string"}}
                            ]
                        },
                        "all_of_two_unions": {
                            "allOf": [
                                {
                                    "anyOf": [
                                        {"properties": {"v": {"type": ["string", "integer"]}}},
                                        {"properties": {"v": {"type": ["string", "boolean"]}}}
                                    ]
                                },
                                {
                                    "anyOf": [
                                        {"properties": {"v": {"type": ["string", "boolean"]}}},
                                        {"properties": {"v": {"type": "string"}}}
                                    ]
                                }
                            ]
                        }
                    }
                }
            }
        })];

        let body = "call:search{\
            opt_str:12345,\
            type_list:true,\
            one_of_str:0,\
            nullable_true:12345,\
            nullable_false:null,\
            only_null:null,\
            enum_str:true,\
            const_str:123,\
            str_or_int:1.5,\
            all_of_narrow_str:42,\
            all_of_narrow_nonnull:null,\
            all_of_narrow_int:1.5,\
            opt_list:[12345,true,0],\
            opt_nullable_list:[12345,null,true],\
            opt_tuple_2020:[true,7,12345],\
            opt_tuple_draft07:[12345,7,true],\
            opt_dict:{a:12345,b:true,c:null},\
            all_of_prop_and_extra:{k:42,extra:true},\
            all_of_prefix_and_items:[42,true],\
            all_of_two_unions:{v:42}\
        }";
        assert_eq!(
            parse(body, &tools).unwrap().1,
            json!({
                "opt_str": "12345",
                "type_list": "true",
                "one_of_str": "0",
                "nullable_true": "12345",
                "nullable_false": "null",
                "only_null": null,
                "enum_str": "true",
                "const_str": "123",
                "str_or_int": "1.5",
                "all_of_narrow_str": "42",
                "all_of_narrow_nonnull": "null",
                "all_of_narrow_int": "1.5",
                "opt_list": ["12345", "true", "0"],
                "opt_nullable_list": ["12345", null, "true"],
                "opt_tuple_2020": ["true", 7, "12345"],
                "opt_tuple_draft07": ["12345", 7, "true"],
                "opt_dict": {"a": "12345", "b": "true", "c": null},
                "all_of_prop_and_extra": {"k": "42", "extra": "true"},
                "all_of_prefix_and_items": ["42", "true"],
                "all_of_two_unions": {"v": "42"}
            })
        );

        let second = "call:search{\
            opt_str:null,\
            type_list:null,\
            one_of_str:null,\
            nullable_true:null,\
            nullable_false:12345,\
            enum_str:123,\
            str_or_int:42,\
            all_of_narrow_int:42,\
            opt_list:null,\
            opt_dict:null,\
            all_of_two_unions:{v:true}\
        }";
        assert_eq!(
            parse(second, &tools).unwrap().1,
            json!({
                "opt_str": null,
                "type_list": null,
                "one_of_str": null,
                "nullable_true": null,
                "nullable_false": "12345",
                "enum_str": "123",
                "str_or_int": 42,
                "all_of_narrow_int": 42,
                "opt_list": null,
                "opt_dict": null,
                "all_of_two_unions": {"v": true}
            })
        );

        // JSON Schema 2020-12 section 6.1.1 treats zero-fraction floats as integers.
        assert_eq!(
            parse("call:search{str_or_int:1.0}", &tools).unwrap().1,
            json!({"str_or_int": 1.0})
        );
        assert_eq!(
            parse("call:search{str_or_int:1e2}", &tools).unwrap().1,
            json!({"str_or_int": 1e2})
        );
    }

    #[test]
    fn partial_union_branches_preserve_all_of_and_unconstrained_containers() {
        let all_of_partial = [json!({
            "function": {
                "name": "partial",
                "parameters": {
                    "allOf": [
                        {
                            "type": "object",
                            "properties": {"k": {"type": ["string", "integer"]}}
                        },
                        {
                            "anyOf": [
                                {
                                    "type": "object",
                                    "properties": {
                                        "kind": {"const": "a"},
                                        "k": {"type": "string"}
                                    }
                                },
                                {
                                    "type": "object",
                                    "properties": {
                                        "kind": {"const": "b"},
                                        "other": {"type": "boolean"}
                                    }
                                }
                            ]
                        }
                    ]
                }
            }
        })];
        // Branch 2 leaves `k` unconstrained, so base `["string", "integer"]` is preserved.
        assert_eq!(
            parse(
                "call:partial{kind:<|\"|>b<|\"|>,k:42,other:true}",
                &all_of_partial
            )
            .unwrap()
            .1,
            json!({"kind": "b", "k": 42, "other": true})
        );
        // Base `["string", "integer"]` still narrows booleans to strings.
        assert_eq!(
            parse(
                "call:partial{kind:<|\"|>b<|\"|>,k:true,other:true}",
                &all_of_partial
            )
            .unwrap()
            .1,
            json!({"kind": "b", "k": "true", "other": true})
        );

        // Nested `anyOf` under `allOf` with an incompatible `null` branch still
        // preserves base constraints from the compatible branch.
        let nested_all_of_partial = [json!({
            "function": {
                "name": "nested_partial",
                "parameters": {
                    "allOf": [
                        {
                            "type": "object",
                            "properties": {"k": {"type": ["string", "integer"]}}
                        },
                        {
                            "anyOf": [
                                {
                                    "anyOf": [
                                        {
                                            "type": "object",
                                            "properties": {"k": {"type": "string"}}
                                        },
                                        {
                                            "type": "object",
                                            "properties": {"other": {"type": "boolean"}}
                                        }
                                    ]
                                },
                                {"type": "null"}
                            ]
                        }
                    ]
                }
            }
        })];
        assert_eq!(
            parse(
                "call:nested_partial{k:42,other:true}",
                &nested_all_of_partial
            )
            .unwrap()
            .1,
            json!({"k": 42, "other": true})
        );
        assert_eq!(
            parse("call:nested_partial{k:true}", &nested_all_of_partial)
                .unwrap()
                .1,
            json!({"k": "true"})
        );

        // When branch 2 explicitly forbids unknown properties, only branch 1 can match `k`.
        let all_of_forbid = [json!({
            "function": {
                "name": "forbid",
                "parameters": {
                    "allOf": [
                        {
                            "type": "object",
                            "properties": {"k": {"type": ["string", "integer"]}}
                        },
                        {
                            "anyOf": [
                                {
                                    "type": "object",
                                    "properties": {"k": {"type": "string"}},
                                    "additionalProperties": false
                                },
                                {
                                    "type": "object",
                                    "properties": {"other": {"type": "boolean"}},
                                    "additionalProperties": false
                                }
                            ]
                        }
                    ]
                }
            }
        })];
        assert_eq!(
            parse("call:forbid{k:42}", &all_of_forbid).unwrap().1,
            json!({"k": "42"})
        );

        // Top-level union of distinct object models still types each model's declared fields.
        let model_union = [json!({
            "function": {
                "name": "union_models",
                "parameters": {
                    "anyOf": [
                        {"type": "object", "properties": {"a_only": {"type": "string"}}},
                        {"type": "object", "properties": {"b_only": {"type": "integer"}}}
                    ]
                }
            }
        })];
        assert_eq!(
            parse("call:union_models{a_only:12345}", &model_union)
                .unwrap()
                .1,
            json!({"a_only": "12345"})
        );

        // Explicit `additionalProperties: true` in a union branch leaves keys unconstrained.
        let open_obj_union = [json!({
            "function": {
                "name": "open_obj",
                "parameters": {
                    "anyOf": [
                        {"type": "object", "properties": {"k": {"type": "string"}}},
                        {"type": "object", "additionalProperties": true}
                    ]
                }
            }
        })];
        assert_eq!(
            parse("call:open_obj{k:123}", &open_obj_union).unwrap().1,
            json!({"k": 123})
        );

        // Union[ModelA, Any/dict] (`true`, `{}`, `{"type": "object"}`, annotated `Any`,
        // or wrapped `{"allOf": [true/{}]}`) leaves properties unconstrained.
        for unconstrained_branch in [
            json!(true),
            json!({}),
            json!({"type": "object"}),
            json!({"description": "any value"}),
            json!({"allOf": [true]}),
            json!({"allOf": [{}]}),
        ] {
            let any_union = [json!({
                "function": {
                    "name": "union_any",
                    "parameters": {
                        "anyOf": [
                            {"type": "object", "properties": {"k": {"type": "string"}}},
                            unconstrained_branch.clone()
                        ]
                    }
                }
            })];
            assert_eq!(
                parse("call:union_any{k:12345}", &any_union).unwrap().1,
                json!({"k": 12345})
            );

            // `allOf: [base, anyOf: [narrow, unconstrained]]` preserves `base` constraints.
            let all_of_with_any = [json!({
                "function": {
                    "name": "all_of_any",
                    "parameters": {
                        "allOf": [
                            {"type": "object", "properties": {"k": {"type": ["string", "integer"]}}},
                            {
                                "anyOf": [
                                    {"type": "object", "properties": {"k": {"type": "string"}}},
                                    unconstrained_branch.clone()
                                ]
                            }
                        ]
                    }
                }
            })];
            assert_eq!(
                parse("call:all_of_any{k:42}", &all_of_with_any).unwrap().1,
                json!({"k": 42})
            );
            assert_eq!(
                parse("call:all_of_any{k:true}", &all_of_with_any)
                    .unwrap()
                    .1,
                json!({"k": "true"})
            );

            // `allOf: [ModelB, unconstrained]` inside a model union behaves identically to `ModelB`.
            let wrapped_model_union = [json!({
                "function": {
                    "name": "wrapped_models",
                    "parameters": {
                        "anyOf": [
                            {"type": "object", "properties": {"a_only": {"type": "string"}}},
                            {
                                "allOf": [
                                    {"type": "object", "properties": {"b_only": {"type": "integer"}}},
                                    unconstrained_branch
                                ]
                            }
                        ]
                    }
                }
            })];
            assert_eq!(
                parse("call:wrapped_models{a_only:12345}", &wrapped_model_union)
                    .unwrap()
                    .1,
                json!({"a_only": "12345"})
            );
        }

        // Empty model (`properties: {}`) stays a constrained model branch in a model union.
        let empty_model_union = [json!({
            "function": {
                "name": "empty_model",
                "parameters": {
                    "anyOf": [
                        {"type": "object", "properties": {"k": {"type": "string"}}},
                        {"type": "object", "properties": {}}
                    ]
                }
            }
        })];
        assert_eq!(
            parse("call:empty_model{k:12345}", &empty_model_union)
                .unwrap()
                .1,
            json!({"k": "12345"})
        );

        // Nested property under annotated `additionalProperties` stays unconstrained.
        let nested_annotated_any = [json!({
            "function": {
                "name": "nested_any",
                "parameters": {
                    "anyOf": [
                        {
                            "type": "object",
                            "properties": {
                                "k": {
                                    "type": "object",
                                    "properties": {"x": {"type": "string"}}
                                }
                            }
                        },
                        {
                            "type": "object",
                            "additionalProperties": {"description": "any"}
                        }
                    ]
                }
            }
        })];
        assert_eq!(
            parse("call:nested_any{k:{x:12345}}", &nested_annotated_any)
                .unwrap()
                .1,
            json!({"k": {"x": 12345}})
        );

        // Tuple branches forbidding out-of-range tails (`items: false` / `additionalItems: false`)
        // prune via `CollectOutcome::Forbidden` so sibling array branches still type index >= 1.
        let tuple_forbid_union = [json!({
            "function": {
                "name": "tuple_forbid",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "draft2020": {
                            "anyOf": [
                                {"prefixItems": [{"type": "string"}], "items": false},
                                {"type": "array", "items": {"type": "string"}}
                            ]
                        },
                        "draft07": {
                            "anyOf": [
                                {"items": [{"type": "string"}], "additionalItems": false},
                                {"type": "array", "items": {"type": "string"}}
                            ]
                        },
                        "open_tail": {
                            "anyOf": [
                                {"prefixItems": [{"type": "string"}]},
                                {"type": "array", "items": {"type": "string"}}
                            ]
                        }
                    }
                }
            }
        })];
        assert_eq!(
            parse(
                "call:tuple_forbid{draft2020:[1,2],draft07:[1,2],open_tail:[1,2]}",
                &tuple_forbid_union
            )
            .unwrap()
            .1,
            json!({"draft2020": ["1", "2"], "draft07": ["1", "2"], "open_tail": ["1", 2]})
        );

        // Unconstrained array branch in a union prevents coercing bare numbers to strings.
        let array_union = [json!({
            "function": {
                "name": "arr_union",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "xs": {
                            "anyOf": [
                                {"type": "array", "items": {"type": "string"}},
                                {"type": "array"}
                            ]
                        },
                        "narrowed": {
                            "allOf": [
                                {"type": "array", "items": {"type": ["string", "integer"]}},
                                {
                                    "anyOf": [
                                        {"type": "array", "items": {"type": "string"}},
                                        {"type": "array", "minItems": 1}
                                    ]
                                }
                            ]
                        }
                    }
                }
            }
        })];
        assert_eq!(
            parse("call:arr_union{xs:[123],narrowed:[42,true]}", &array_union)
                .unwrap()
                .1,
            json!({"xs": [123], "narrowed": [42, "true"]})
        );
    }

    #[test]
    fn deeply_nested_and_wide_union_schemas_stay_bounded() {
        // Alternating allOf/anyOf exceeding MAX_SCHEMA_DEPTH = 128 must fail open cleanly.
        let mut alternating = json!({"type": "object", "properties": {"id": {"type": "string"}}});
        for i in 0..160 {
            alternating = if i % 2 == 0 {
                json!({"allOf": [alternating]})
            } else {
                json!({"anyOf": [alternating, {"type": "null"}]})
            };
        }
        let deep_tools = [json!({"function": {"name": "deep", "parameters": alternating}})];
        assert_eq!(
            parse("call:deep{id:12345}", &deep_tools).unwrap().1,
            json!({"id": 12345})
        );

        // Pure `allOf` chain exceeding MAX_SCHEMA_DEPTH exercises `collect_all_of`'s depth guard.
        let mut deep_all_of = json!({"type": "object", "properties": {"id": {"type": "string"}}});
        for _ in 0..160 {
            deep_all_of = json!({"allOf": [deep_all_of]});
        }
        let deep_all_of_tools =
            [json!({"function": {"name": "deep_all", "parameters": deep_all_of}})];
        assert_eq!(
            parse("call:deep_all{id:12345}", &deep_all_of_tools)
                .unwrap()
                .1,
            json!({"id": 12345})
        );

        // Deep leaf schema exercises `MaskCache::mask_inner`'s depth guard directly.
        let mut deep_leaf = json!({"type": "string"});
        for i in 0..160 {
            deep_leaf = if i % 2 == 0 {
                json!({"allOf": [deep_leaf]})
            } else {
                json!({"anyOf": [deep_leaf]})
            };
        }
        let deep_leaf_tools = [json!({
            "function": {
                "name": "deep_leaf",
                "parameters": {"type": "object", "properties": {"id": deep_leaf}}
            }
        })];
        assert_eq!(
            parse("call:deep_leaf{id:12345}", &deep_leaf_tools)
                .unwrap()
                .1,
            json!({"id": 12345})
        );

        // Exactly MAX_SCHEMA_BRANCHES (256) branches are NOT truncated.
        let exact_branches: Vec<Value> = (0..MAX_SCHEMA_BRANCHES)
            .map(|_| json!({"type": "object", "properties": {"k": {"type": "string"}}}))
            .collect();
        let exact_tools = [json!({
            "function": {"name": "exact", "parameters": {"anyOf": exact_branches}}
        })];
        assert_eq!(
            parse("call:exact{k:12345}", &exact_tools).unwrap().1,
            json!({"k": "12345"})
        );

        // Wide heterogeneous union (> MAX_SCHEMA_BRANCHES) fails open regardless of branch order.
        let mut wide_str_first: Vec<Value> = (0..MAX_SCHEMA_BRANCHES)
            .map(|_| json!({"type": "object", "properties": {"k": {"type": "string"}}}))
            .collect();
        wide_str_first.push(json!({"type": "object", "properties": {"k": {"type": "integer"}}}));
        let mut wide_int_first = vec![json!({
            "type": "object",
            "properties": {"k": {"type": "integer"}}
        })];
        wide_int_first.extend(
            (0..MAX_SCHEMA_BRANCHES)
                .map(|_| json!({"type": "object", "properties": {"k": {"type": "string"}}})),
        );
        for branches in [wide_str_first, wide_int_first] {
            let schema = json!({"anyOf": branches});
            let (mut resolver, root) = SchemaResolver::new(Some(&schema));
            assert_eq!(resolver.property_schema(root, "k"), SchemaId::UNCONSTRAINED);
            let tools = [json!({"function": {"name": "wide", "parameters": schema}})];
            assert_eq!(
                parse("call:wide{k:12345}", &tools).unwrap().1,
                json!({"k": 12345})
            );
        }

        // Small Cartesian product (17 x 17 = 289 > 256) fails open regardless of branch order.
        let mut left_int_first: Vec<Value> = (0..16)
            .map(|_| json!({"properties": {"k": {"type": "integer"}}}))
            .collect();
        left_int_first.push(json!({"properties": {"k": {"type": "string"}}}));
        let mut left_str_first = vec![json!({"properties": {"k": {"type": "string"}}})];
        left_str_first.extend((0..16).map(|_| json!({"properties": {"k": {"type": "integer"}}})));
        let right_str: Vec<Value> = (0..17)
            .map(|_| json!({"properties": {"k": {"type": "string"}}}))
            .collect();
        for left in [left_int_first, left_str_first] {
            let schema = json!({"allOf": [{"anyOf": left}, {"anyOf": right_str.clone()}]});
            let (mut resolver, root) = SchemaResolver::new(Some(&schema));
            assert_eq!(resolver.property_schema(root, "k"), SchemaId::UNCONSTRAINED);
            let tools = [json!({"function": {"name": "cart", "parameters": schema}})];
            assert_eq!(
                parse("call:cart{k:12345}", &tools).unwrap().1,
                json!({"k": 12345})
            );
        }
    }

    #[test]
    fn large_containers_with_cartesian_unions_parse_linearly() {
        // Adversarial ~10 KiB schema combining a 200-branch scalar union with
        // 8 two-branch anyOf wrappers and a 100,000-element array body (~200 KiB).
        let scalar_union: Vec<Value> = (0..200).map(|_| json!({"type": "string"})).collect();
        let make_schema = |empty_branches: bool| {
            let mut all_of = vec![json!({
                "type": "object",
                "properties": {
                    "a": {
                        "type": "array",
                        "items": {"anyOf": scalar_union.clone()}
                    }
                }
            })];
            for _ in 0..8 {
                if empty_branches {
                    all_of.push(json!({
                        "anyOf": [
                            {"properties": {"a": {}}},
                            {"properties": {"a": {}}}
                        ]
                    }));
                } else {
                    all_of.push(json!({
                        "anyOf": [
                            {"properties": {"a": {"minItems": 0}}},
                            {"properties": {"a": {"minItems": 1}}}
                        ]
                    }));
                }
            }
            json!({"allOf": all_of})
        };

        let n = 100_000;
        let mut body = String::with_capacity(n * 2 + 16);
        body.push_str("call:f{a:[");
        for i in 0..n {
            if i > 0 {
                body.push(',');
            }
            body.push('1');
        }
        body.push_str("]}");

        for empty_branches in [true, false] {
            let tools = [json!({
                "function": {"name": "f", "parameters": make_schema(empty_branches)}
            })];
            let (_, args) = parse(&body, &tools).unwrap();
            let arr = args["a"].as_array().unwrap();
            assert_eq!(arr.len(), n);
            assert_eq!(arr[0], json!("1"));
            assert_eq!(arr[n - 1], json!("1"));
        }

        // Repeated objects inside a large array reuse cached object plans and property states.
        let mut obj_all_of = vec![json!({
            "type": "object",
            "properties": {
                "a": {
                    "type": "array",
                    "items": {"type": "object", "properties": {"k": {"type": "string"}}}
                }
            }
        })];
        for _ in 0..8 {
            obj_all_of.push(json!({
                "anyOf": [
                    {"properties": {"a": {"minItems": 0}}},
                    {"properties": {"a": {"minItems": 1}}}
                ]
            }));
        }
        let obj_tools = [json!({
            "function": {"name": "objs", "parameters": {"allOf": obj_all_of}}
        })];
        let m = 20_000;
        let mut obj_body = String::with_capacity(m * 6 + 20);
        obj_body.push_str("call:objs{a:[");
        for i in 0..m {
            if i > 0 {
                obj_body.push(',');
            }
            obj_body.push_str("{k:1}");
        }
        obj_body.push_str("]}");
        let (_, args) = parse(&obj_body, &obj_tools).unwrap();
        let arr = args["a"].as_array().unwrap();
        assert_eq!(arr.len(), m);
        assert_eq!(arr[0], json!({"k": "1"}));
        assert_eq!(arr[m - 1], json!({"k": "1"}));

        // Large object with many undeclared keys resolves `additionalProperties` once.
        let mut dict_all_of = vec![json!({
            "type": "object",
            "additionalProperties": {"anyOf": scalar_union}
        })];
        for _ in 0..8 {
            dict_all_of.push(json!({
                "anyOf": [
                    {"minProperties": 0},
                    {"minProperties": 1}
                ]
            }));
        }
        let dict_tools = [json!({
            "function": {"name": "dict", "parameters": {"allOf": dict_all_of}}
        })];
        let mut dict_body = String::with_capacity(m * 10 + 16);
        dict_body.push_str("call:dict{");
        for i in 0..m {
            if i > 0 {
                dict_body.push(',');
            }
            use std::fmt::Write;
            let _ = write!(&mut dict_body, "k{i}:1");
        }
        dict_body.push('}');
        let (_, args) = parse(&dict_body, &dict_tools).unwrap();
        let map = args.as_object().unwrap();
        assert_eq!(map.len(), m);
        assert_eq!(map["k0"], json!("1"));
        assert_eq!(map[&format!("k{}", m - 1)], json!("1"));
    }

    #[test]
    fn adversarial_wide_and_deep_schemas_stay_bounded_in_time_and_memory() {
        use std::fmt::Write;

        // Counterexample 1: 2000-element `prefixItems` + 500 `allOf` `items` + 8 two-branch `anyOf`.
        let prefix_items: Vec<Value> = (0..2000).map(|_| json!({"type": "string"})).collect();
        let mut ce1_all_of = vec![json!({"type": "array", "prefixItems": prefix_items})];
        for _ in 0..500 {
            ce1_all_of.push(json!({"items": {"type": "string"}}));
        }
        for _ in 0..8 {
            ce1_all_of.push(json!({
                "anyOf": [
                    {"items": {"minLength": 0}},
                    {"items": {"minLength": 1}}
                ]
            }));
        }
        let ce1_schema = json!({
            "type": "object",
            "properties": {"a": {"allOf": ce1_all_of}}
        });
        let ce1_tools = [json!({"function": {"name": "ce1", "parameters": ce1_schema.clone()}})];
        let mut ce1_body = String::with_capacity(2000 * 2 + 16);
        ce1_body.push_str("call:ce1{a:[");
        for i in 0..2000 {
            if i > 0 {
                ce1_body.push(',');
            }
            ce1_body.push('1');
        }
        ce1_body.push_str("]}");
        let (_, ce1_args) = parse(&ce1_body, &ce1_tools).unwrap();
        assert_eq!(ce1_args["a"].as_array().unwrap().len(), 2000);
        let (mut ce1_resolver, ce1_root) = SchemaResolver::new(Some(&ce1_schema));
        let ce1_arr = ce1_resolver.property_schema(ce1_root, "a");
        for i in 0..2000 {
            assert_eq!(
                ce1_resolver.item_schema(ce1_arr, i),
                SchemaId::UNCONSTRAINED
            );
        }
        assert!(ce1_resolver.stored_pointers <= MAX_RESOLVER_POINTERS);

        // Counterexample 2: 1000 `properties` + 500 `allOf` `additionalProperties` + 8 two-branch `anyOf`.
        let mut props = Map::new();
        for i in 0..1000 {
            props.insert(format!("k{i}"), json!({"type": "string"}));
        }
        let mut ce2_all_of = vec![json!({"type": "object", "properties": props})];
        for _ in 0..500 {
            ce2_all_of.push(json!({"additionalProperties": {"type": "string"}}));
        }
        for _ in 0..8 {
            ce2_all_of.push(json!({
                "anyOf": [
                    {"additionalProperties": {"minLength": 0}},
                    {"additionalProperties": {"minLength": 1}}
                ]
            }));
        }
        let ce2_schema = json!({"allOf": ce2_all_of});
        let ce2_tools = [json!({"function": {"name": "ce2", "parameters": ce2_schema.clone()}})];
        let mut ce2_body = String::with_capacity(1000 * 8 + 16);
        ce2_body.push_str("call:ce2{");
        for i in 0..1000 {
            if i > 0 {
                ce2_body.push(',');
            }
            let _ = write!(&mut ce2_body, "k{i}:1");
        }
        ce2_body.push('}');
        let (_, ce2_args) = parse(&ce2_body, &ce2_tools).unwrap();
        assert_eq!(ce2_args.as_object().unwrap().len(), 1000);
        let (mut ce2_resolver, ce2_root) = SchemaResolver::new(Some(&ce2_schema));
        for i in 0..1000 {
            assert_eq!(
                ce2_resolver.property_schema(ce2_root, &format!("k{i}")),
                SchemaId::UNCONSTRAINED
            );
        }
        assert!(ce2_resolver.stored_pointers <= MAX_RESOLVER_POINTERS);

        // Counterexample 3: Compact (~25 KiB) nested `allOf` binary-path state explosion.
        // Bit-chain `k` forks into distinct `l`/`r` subtrees at depth `k` so every path
        // in `{l, r}^depth` resolves to a distinct pointer set.
        fn build_linear_chain(depth: usize, leaf: &Value) -> Value {
            let mut node = leaf.clone();
            for _ in 0..depth {
                node = json!({
                    "type": "object",
                    "additionalProperties": node
                });
            }
            node
        }

        fn build_bit_chain(bit_depth: usize, total_depth: usize, leaf: &Value) -> Value {
            let rem = total_depth - bit_depth - 1;
            let mut node = json!({
                "type": "object",
                "properties": {
                    "l": build_linear_chain(rem, leaf),
                    "r": build_linear_chain(rem, leaf)
                }
            });
            for _ in 0..bit_depth {
                node = json!({
                    "type": "object",
                    "additionalProperties": node
                });
            }
            node
        }

        fn build_binary_body(depth: usize, out: &mut String) {
            if depth == 0 {
                out.push('1');
                return;
            }
            out.push_str("{l:");
            build_binary_body(depth - 1, out);
            out.push_str(",r:");
            build_binary_body(depth - 1, out);
            out.push('}');
        }

        let leaf_str = json!({"type": "string"});
        let leaf_min0 = json!({"minLength": 0});
        let leaf_min1 = json!({"minLength": 1});
        let make_binary_schema = |depth: usize, num_any_of: usize| {
            let mut all_of = Vec::with_capacity(depth + num_any_of);
            for bit_depth in 0..depth {
                all_of.push(build_bit_chain(bit_depth, depth, &leaf_str));
            }
            for _ in 0..num_any_of {
                all_of.push(json!({
                    "anyOf": [
                        build_linear_chain(depth, &leaf_min0),
                        build_linear_chain(depth, &leaf_min1)
                    ]
                }));
            }
            json!({"allOf": all_of})
        };

        // Exact wide depth-16 chain (16 `allOf` + 8 two-branch `anyOf`) trips per-GroupSet pointer cap.
        let ce3_wide = make_binary_schema(16, 8);
        assert!(serde_json::to_string(&ce3_wide).unwrap().len() < 40_000);
        let ce3_wide_tools = [json!({"function": {"name": "ce3w", "parameters": ce3_wide}})];
        let mut ce3_wide_body = String::from("call:ce3w");
        build_binary_body(16, &mut ce3_wide_body);
        let (_, ce3_wide_args) = parse(&ce3_wide_body, &ce3_wide_tools).unwrap();
        assert!(ce3_wide_args.is_object());

        // Narrower depth-12 binary chain (12 `allOf` + 4 two-branch `anyOf`: 16 groups x 16 ptrs = 256 <= 4096)
        // bypasses per-GroupSet caps and explicitly exercises resolver-wide pointer and work caps.
        let ce3_narrow = make_binary_schema(12, 4);
        assert!(serde_json::to_string(&ce3_narrow).unwrap().len() < 25_000);
        let ce3_narrow_tools = [json!({
            "function": {"name": "ce3n", "parameters": ce3_narrow.clone()}
        })];
        let mut ce3_narrow_body = String::from("call:ce3n");
        build_binary_body(12, &mut ce3_narrow_body);
        let (_, ce3_narrow_args) = parse(&ce3_narrow_body, &ce3_narrow_tools).unwrap();
        assert!(ce3_narrow_args.is_object());
        let (mut ce3_resolver, ce3_root) = SchemaResolver::new(Some(&ce3_narrow));
        let mut stack = vec![(ce3_root, 0usize)];
        let mut hit_unconstrained = false;
        while let Some((state, d)) = stack.pop() {
            if d == 12 {
                continue;
            }
            for key in ["l", "r"] {
                let next = ce3_resolver.property_schema(state, key);
                if next == SchemaId::UNCONSTRAINED {
                    hit_unconstrained = true;
                } else {
                    stack.push((next, d + 1));
                }
            }
        }
        assert!(hit_unconstrained);
        assert!(ce3_resolver.stored_pointers <= MAX_RESOLVER_POINTERS);

        // Depth-127 `allOf` chain wrapping a wide `anyOf` fails open on the first
        // depth-128 branch in both `collect_declared_keys` and `collect_max_tuple_len`.
        let wide_obj_branches: Vec<Value> = (0..1000)
            .map(|_| json!({"type": "object", "properties": {"k": {"type": "string"}}}))
            .collect();
        let mut depth127_obj = json!({"anyOf": wide_obj_branches});
        for _ in 0..(MAX_SCHEMA_DEPTH - 1) {
            depth127_obj = json!({"allOf": [depth127_obj]});
        }
        let (mut d127_obj_res, d127_obj_root) = SchemaResolver::new(Some(&depth127_obj));
        assert_eq!(
            d127_obj_res.property_schema(d127_obj_root, "k"),
            SchemaId::UNCONSTRAINED
        );
        assert!(matches!(
            d127_obj_res.states[d127_obj_root.0].object_plan,
            Some(CachedPlan::Unconstrained)
        ));
        assert!(d127_obj_res.work_remaining > MAX_RESOLVER_WORK - 512);

        let wide_arr_branches: Vec<Value> = (0..1000)
            .map(|_| json!({"type": "array", "prefixItems": [{"type": "string"}]}))
            .collect();
        let mut depth127_arr = json!({"anyOf": wide_arr_branches});
        for _ in 0..(MAX_SCHEMA_DEPTH - 1) {
            depth127_arr = json!({"allOf": [depth127_arr]});
        }
        let (mut d127_arr_res, d127_arr_root) = SchemaResolver::new(Some(&depth127_arr));
        assert_eq!(
            d127_arr_res.item_schema(d127_arr_root, 0),
            SchemaId::UNCONSTRAINED
        );
        assert!(matches!(
            d127_arr_res.states[d127_arr_root.0].array_plan,
            Some(CachedPlan::Unconstrained)
        ));
        assert!(d127_arr_res.work_remaining > MAX_RESOLVER_WORK - 512);
    }
}
