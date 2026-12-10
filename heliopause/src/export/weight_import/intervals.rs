/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! In-place overlap index for strided fields whose destination envelopes may interleave.

pub(crate) struct Interval<T> {
    start: u64,
    end: u64,
    right_start: u64,
    field: T,
}

impl<T> Interval<T> {
    pub(crate) fn new(start: u64, end: u64, field: T) -> Self {
        Self {
            start,
            end,
            right_start: 0,
            field,
        }
    }
}

/// Each root owns the largest end in its subtree. The median start divides the
/// remaining fields into two balanced subtrees, without allocating a second array.
pub(crate) fn index<T>(items: &mut [Interval<T>]) {
    if items.len() <= 1 {
        return;
    }
    let max = items.iter().enumerate().max_by_key(|(_, item)| item.end).unwrap().0;
    items.swap(0, max);
    let (root, rest) = items.split_first_mut().unwrap();
    let mid = rest.len() / 2;
    root.right_start = rest.select_nth_unstable_by_key(mid, |item| item.start).1.start;
    let (left, right) = rest.split_at_mut(mid);
    index(left);
    index(right);
}

/// Only one start partition per depth can straddle `end`. In partitions wholly
/// below `end`, each visited root either yields a field or prunes its subtree.
pub(crate) fn visit<T, E>(
    items: &[Interval<T>],
    start: u64,
    end: u64,
    f: &mut impl FnMut(&T) -> Result<(), E>,
) -> Result<(), E> {
    let Some((root, rest)) = items.split_first() else {
        return Ok(());
    };
    if root.end <= start {
        return Ok(());
    }
    if root.start < end {
        f(&root.field)?;
    }
    let (left, right) = rest.split_at(rest.len() / 2);
    visit(left, start, end, f)?;
    if root.right_start < end {
        visit(right, start, end, f)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn visits_each_intersecting_field_including_nested_and_equal_envelopes() {
        let ranges = [(18, 28), (6, 8), (2, 7), (0, 30), (6, 8), (12, 27), (2, 4), (32, 35)];
        let mut items: Vec<_> = ranges.iter().enumerate()
            .map(|(i, &(a, b))| Interval::new(a, b, i))
            .collect();
        index(&mut items);
        for start in 0..36 {
            for end in start + 1..=36 {
                let mut seen = Vec::new();
                visit(&items, start, end, &mut |&i| {
                    seen.push(i);
                    Ok::<_, ()>(())
                })
                .unwrap();
                seen.sort_unstable();
                let expected: Vec<_> = ranges.iter().enumerate()
                    .filter_map(|(i, &(a, b))| (a < end && b > start).then_some(i))
                    .collect();
                assert_eq!(seen, expected, "view [{start}, {end})");
            }
        }
    }
}
