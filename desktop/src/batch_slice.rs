use serde::{Deserialize, Serialize};

/// Axis numbers are zero-based in the service protocol. For key groups the
/// single axis uses the actual numeric suffix, which may be sparse.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub(crate) struct SliceCandidate {
    pub id: String,
    pub label: String,
    pub shape: Vec<usize>,
    pub axes: Vec<usize>,
    pub suffixes: Option<Vec<u64>>,
}

impl SliceCandidate {
    pub fn has_key_gaps(&self) -> bool {
        // The data service sends unique numeric suffixes in ascending order.
        self.suffixes.as_ref().is_some_and(|values| {
            values
                .first()
                .zip(values.last())
                .is_some_and(|(first, last)| last - first > (values.len() - 1) as u64)
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
pub(crate) struct SliceTarget {
    pub id: String,
    pub axis: usize,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Deserialize, Serialize)]
pub(crate) struct SlicePlan {
    pub index: u64,
    pub targets: Vec<SliceTarget>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub extra_bars: Vec<SliceLayer>,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
pub(crate) struct SliceLayer {
    pub index: u64,
    pub targets: Vec<SliceTarget>,
}

impl SlicePlan {
    fn layers(&self) -> impl Iterator<Item = (u64, &[SliceTarget])> {
        std::iter::once((self.index, self.targets.as_slice()))
            .chain(
                self.extra_bars
                    .iter()
                    .map(|b| (b.index, b.targets.as_slice())),
            )
            .filter(|(_, targets)| !targets.is_empty())
    }
}

pub(crate) const MAX_SLICE_BARS: usize = 5;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SliceBar {
    pub id: usize,
    pub column: usize,
    pub index: u64,
}

pub(crate) struct SliceEditor {
    pub rows: Vec<SliceRow>,
    pub bars: Vec<SliceBar>,
    pub active_id: Option<usize>,
    committed: Option<(Vec<SliceRow>, Vec<SliceBar>, Option<usize>)>,
}

impl Default for SliceEditor {
    fn default() -> Self {
        Self {
            rows: Vec::new(),
            bars: vec![SliceBar {
                id: 0,
                column: 0,
                index: 0,
            }],
            active_id: Some(0),
            committed: None,
        }
    }
}

#[derive(Clone)]
pub(crate) struct SliceRow {
    pub id: String,
    pub offset: usize,
}

impl SliceRow {
    pub fn aligned_axis<'a>(
        &self,
        column: usize,
        candidates: &'a [SliceCandidate],
    ) -> Option<(&'a SliceCandidate, usize)> {
        let candidate = candidates.iter().find(|c| c.id == self.id)?;
        let axis = column.checked_sub(self.offset)?;
        candidate.axes.contains(&axis).then_some((candidate, axis))
    }
}

pub(crate) enum SliceEdit {
    Add(String),
    Remove(String),
    Offset(String, usize),
    Column(usize),
    Index(u64),
    AddBar,
    RemoveBar(usize),
    SelectBar(usize),
    MoveBar(usize, usize),
    Clear,
}

#[derive(Clone, Copy, Default, PartialEq, Eq, Hash)]
pub(crate) struct SliceDomain(Option<(u64, u64)>);

impl SliceDomain {
    pub fn bounds(self) -> Option<(u64, u64)> {
        self.0
    }

    /// Normalized integer ticks, all exactly representable by the f32 slider.
    /// Adjacent index buttons always move by one actual suffix, even on huge spans.
    pub fn slider_max(self) -> u32 {
        const MAX_TICK: u64 = (1 << 24) - 1;
        self.0.map_or(0, |(lo, hi)| (hi - lo).min(MAX_TICK) as u32)
    }

    pub fn slider_position(self, index: u64) -> u32 {
        let Some((lo, hi)) = self.0 else { return 0 };
        let span = u128::from(hi - lo);
        if span == 0 {
            return 0;
        }
        let offset = u128::from(index.clamp(lo, hi) - lo);
        ((offset * u128::from(self.slider_max()) + span / 2) / span) as u32
    }

    pub fn slider_index(self, position: u32) -> u64 {
        let Some((lo, hi)) = self.0 else { return 0 };
        let max_tick = self.slider_max();
        if max_tick == 0 {
            return lo;
        }
        let position = u128::from(position.min(max_tick));
        let ticks = u128::from(max_tick);
        lo + ((position * u128::from(hi - lo) + ticks / 2) / ticks) as u64
    }
}

impl SliceEditor {
    pub fn active_bar(&self) -> Option<&SliceBar> {
        self.bars.iter().find(|bar| Some(bar.id) == self.active_id)
    }

    pub(crate) fn aligned_axes<'a>(
        &self,
        candidates: &'a [SliceCandidate],
    ) -> impl Iterator<Item = (&'a SliceCandidate, usize)> {
        self.active_bar()
            .into_iter()
            .flat_map(move |bar| self.axes_at(bar.column, candidates))
    }

    fn axes_at<'a>(
        &self,
        column: usize,
        candidates: &'a [SliceCandidate],
    ) -> impl Iterator<Item = (&'a SliceCandidate, usize)> {
        self.rows
            .iter()
            .filter_map(move |row| row.aligned_axis(column, candidates))
    }

    pub fn domain(&self, candidates: &[SliceCandidate]) -> SliceDomain {
        self.active_bar().map_or_else(SliceDomain::default, |bar| {
            self.domain_at(bar.column, candidates)
        })
    }

    pub fn domain_at(&self, column: usize, candidates: &[SliceCandidate]) -> SliceDomain {
        let mut axis_max: Option<u64> = None;
        let mut key_bounds: Option<(u64, u64)> = None;
        for (candidate, axis) in self.axes_at(column, candidates) {
            if let Some(keys) = &candidate.suffixes {
                if let Some((&first, &last)) = keys.first().zip(keys.last()) {
                    key_bounds = Some(
                        key_bounds.map_or((first, last), |(lo, hi)| (lo.min(first), hi.max(last))),
                    );
                }
            } else {
                let Some(last) = candidate.shape.get(axis).and_then(|n| n.checked_sub(1)) else {
                    return SliceDomain::default();
                };
                let last = last as u64;
                axis_max = Some(axis_max.map_or(last, |hi| hi.min(last)));
            }
        }
        let bounds = match (key_bounds, axis_max) {
            (Some((lo, hi)), Some(max)) => (lo <= max).then_some((lo, hi.min(max))),
            (keys, None) => keys,
            (None, Some(max)) => Some((0, max)),
        };
        SliceDomain(bounds)
    }

    pub fn missing_groups<'a>(&self, candidates: &'a [SliceCandidate]) -> Vec<&'a SliceCandidate> {
        self.active_bar()
            .map_or_else(Vec::new, |bar| self.missing_at(bar, candidates))
    }

    pub fn missing_at<'a>(
        &self,
        bar: &SliceBar,
        candidates: &'a [SliceCandidate],
    ) -> Vec<&'a SliceCandidate> {
        if self.domain_at(bar.column, candidates).bounds().is_none() {
            return Vec::new();
        }
        self.axes_at(bar.column, candidates)
            .filter_map(|(candidate, _)| {
                let keys = candidate.suffixes.as_ref()?;
                keys.binary_search(&bar.index).is_err().then_some(candidate)
            })
            .collect()
    }

    pub fn plan(&self, candidates: &[SliceCandidate]) -> Option<SlicePlan> {
        let mut layers = self.bars.iter().filter_map(|bar| {
            let (lo, hi) = self.domain_at(bar.column, candidates).bounds()?;
            if !(lo..=hi).contains(&bar.index) {
                return None;
            }
            let targets = self
                .axes_at(bar.column, candidates)
                .map(|(candidate, axis)| SliceTarget {
                    id: candidate.id.clone(),
                    axis,
                })
                .collect();
            Some(SliceLayer {
                index: bar.index,
                targets,
            })
        });
        let first = layers.next()?;
        Some(SlicePlan {
            index: first.index,
            targets: first.targets,
            extra_bars: layers.collect(),
        })
    }

    /// Resolve collisions around the pointer, preferring the direction of travel on ties.
    pub fn snap_column(&self, id: usize, requested: usize) -> usize {
        let old = self
            .bars
            .iter()
            .find(|bar| bar.id == id)
            .map_or(0, |bar| bar.column);
        let occupied = |column| {
            self.bars
                .iter()
                .any(|bar| bar.id != id && bar.column == column)
        };
        for distance in 0..=self.bars.len() {
            let left = requested.checked_sub(distance);
            let right = requested.checked_add(distance);
            let pair = if requested >= old {
                [right, left]
            } else {
                [left, right]
            };
            if let Some(column) = pair.into_iter().flatten().find(|&column| !occupied(column)) {
                return column;
            }
        }
        old
    }

    fn add_bar(&mut self, preferred: usize) {
        if let Some(id) = (0..MAX_SLICE_BARS).find(|&id| self.bars.iter().all(|b| b.id != id)) {
            let column = self.snap_column(id, preferred);
            self.bars.push(SliceBar {
                id,
                column,
                index: 0,
            });
            self.active_id = Some(id);
        }
    }

    pub fn edit(&mut self, edit: SliceEdit, candidates: &[SliceCandidate]) {
        match edit {
            SliceEdit::Add(id) => {
                let Some(c) = candidates.iter().find(|c| c.id == id) else {
                    return;
                };
                let Some(&first) = c.axes.first() else { return };
                if self.rows.iter().any(|row| row.id == id) {
                    return;
                }
                let column = self.active_bar().map_or(first, |bar| bar.column);
                let axis = c
                    .axes
                    .iter()
                    .copied()
                    .filter(|&a| a <= column)
                    .max()
                    .unwrap_or(first);
                self.rows.push(SliceRow {
                    id,
                    offset: column.saturating_sub(axis),
                });
            }
            SliceEdit::Remove(id) => self.rows.retain(|row| row.id != id),
            SliceEdit::Offset(id, offset) => {
                if let Some(row) = self.rows.iter_mut().find(|row| row.id == id) {
                    row.offset = offset;
                }
            }
            SliceEdit::Column(column) => {
                if let Some(bar) = self.bars.iter().find(|bar| bar.column == column) {
                    self.active_id = Some(bar.id);
                } else if let Some(bar) = self
                    .bars
                    .iter_mut()
                    .find(|bar| Some(bar.id) == self.active_id)
                {
                    bar.column = column;
                } else {
                    self.add_bar(column);
                }
            }
            SliceEdit::Index(index) => {
                if let Some((lo, hi)) = self.domain(candidates).bounds()
                    && let Some(bar) = self
                        .bars
                        .iter_mut()
                        .find(|bar| Some(bar.id) == self.active_id)
                {
                    bar.index = index.clamp(lo, hi);
                }
                return;
            }
            SliceEdit::AddBar => {
                let preferred = self
                    .active_bar()
                    .map_or(0, |bar| bar.column.saturating_add(1));
                self.add_bar(preferred);
            }
            SliceEdit::RemoveBar(id) => {
                if let Some(position) = self.bars.iter().position(|bar| bar.id == id) {
                    let removed = self.bars.remove(position);
                    if self.active_id == Some(id) {
                        self.active_id = self
                            .bars
                            .iter()
                            .min_by_key(|bar| bar.column.abs_diff(removed.column))
                            .map(|bar| bar.id);
                    }
                }
            }
            SliceEdit::SelectBar(id) => {
                if self.bars.iter().any(|bar| bar.id == id) {
                    self.active_id = Some(id);
                }
            }
            SliceEdit::MoveBar(id, requested) => {
                let column = self.snap_column(id, requested);
                if let Some(bar) = self.bars.iter_mut().find(|bar| bar.id == id) {
                    bar.column = column;
                    self.active_id = Some(id);
                }
            }
            SliceEdit::Clear => {
                let committed = self.committed.take();
                *self = Self::default();
                self.committed = committed;
            }
        }
        self.fit(candidates);
    }

    fn fit(&mut self, candidates: &[SliceCandidate]) {
        for i in 0..self.bars.len() {
            let bar = self.bars[i];
            if let Some((lo, hi)) = self.domain_at(bar.column, candidates).bounds() {
                self.bars[i].index = bar.index.clamp(lo, hi);
            }
        }
    }

    fn matches_applied(
        &mut self,
        candidates: &[SliceCandidate],
        applied: Option<&SlicePlan>,
    ) -> bool {
        self.rows
            .retain(|r| candidates.iter().any(|c| c.id == r.id));
        self.fit(candidates);
        let current = self.plan(candidates);
        current
            .iter()
            .flat_map(SlicePlan::layers)
            .eq(applied.into_iter().flat_map(SlicePlan::layers))
    }

    /// Keep the user's arrangement across normal replies. A legacy script,
    /// changed workspace or failed request can leave a different plan on screen.
    pub fn reconcile(&mut self, candidates: &[SliceCandidate], applied: Option<&SlicePlan>) {
        if !self.matches_applied(candidates, applied) {
            let restored = self
                .committed
                .take()
                .is_some_and(|(rows, bars, active_id)| {
                    self.rows = rows;
                    self.bars = bars;
                    self.active_id = active_id;
                    self.matches_applied(candidates, applied)
                });
            if !restored {
                *self = Self::default();
                if let Some(plan) = applied.filter(|p| p.layers().next().is_some()) {
                    self.restore_plan(plan, candidates);
                }
            }
        }
        self.committed = Some((self.rows.clone(), self.bars.clone(), self.active_id));
    }

    /// When a worker committed a superseded request, only its (bar, axis)
    /// pairs survive. Shared rows fix the distances between those bars.
    fn restore_plan(&mut self, plan: &SlicePlan, candidates: &[SliceCandidate]) {
        use std::collections::HashMap;

        let layers: Vec<_> = plan.layers().take(MAX_SLICE_BARS).collect();
        let mut columns = vec![None; layers.len()];
        let mut next_free = 0usize;
        // Independent sets of rows may be laid out side by side. This keeps
        // their other available dimensions clear of unrelated bars.
        for seed in 0..layers.len() {
            if columns[seed].is_some() {
                continue;
            }
            let mut offsets = HashMap::new();
            let mut stack = vec![(seed, 0i128)];
            let mut component = Vec::new();
            while let Some((i, column)) = stack.pop() {
                if columns[i].is_some() {
                    continue;
                }
                columns[i] = Some(column);
                component.push(i);
                for target in layers[i].1 {
                    let offset = column - target.axis as i128;
                    if offsets.insert(target.id.as_str(), offset).is_some() {
                        continue;
                    }
                    for (other, (_, targets)) in layers.iter().enumerate() {
                        if columns[other].is_none()
                            && let Some(t) = targets.iter().find(|t| t.id == target.id)
                        {
                            stack.push((other, offset + t.axis as i128));
                        }
                    }
                }
            }
            let shift = next_free as i128 - offsets.values().min().copied().unwrap_or(0);
            for i in component {
                columns[i] = columns[i].map(|c| c + shift);
                for t in layers[i].1 {
                    if let Some(offset) = offsets.remove(t.id.as_str())
                        && let Some(c) = candidates.iter().find(|c| c.id == t.id)
                    {
                        let offset = (offset + shift) as usize;
                        next_free = next_free.max(offset.saturating_add(c.shape.len()));
                        self.rows.push(SliceRow {
                            id: t.id.clone(),
                            offset,
                        });
                    }
                }
            }
        }
        self.bars = layers
            .into_iter()
            .enumerate()
            .map(|(id, (index, _))| SliceBar {
                id,
                column: columns[id].unwrap_or(0) as usize,
                index,
            })
            .collect();
        self.active_id = self.bars.first().map(|bar| bar.id);
        self.fit(candidates);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cloud() -> SliceCandidate {
        SliceCandidate {
            id: "cloud".into(),
            label: "Cloud".into(),
            shape: vec![2, 6, 400_000, 3],
            axes: vec![0, 1, 2],
            suffixes: None,
        }
    }

    fn group(id: &str, suffixes: Vec<u64>) -> SliceCandidate {
        SliceCandidate {
            id: id.into(),
            label: format!("{id}*"),
            shape: vec![suffixes.len()],
            axes: vec![0],
            suffixes: Some(suffixes),
        }
    }

    #[test]
    fn offset_aligns_the_suffix_axis_with_a_different_tensor_dimension() {
        let cs = [cloud(), group("tglb", vec![0, 2, 5, 12])];
        let mut editor = SliceEditor::default();
        editor.edit(SliceEdit::Add("cloud".into()), &cs);
        editor.edit(SliceEdit::Add("tglb".into()), &cs);
        assert_eq!(editor.domain(&cs).bounds(), Some((0, 1)));
        editor.edit(SliceEdit::Offset("tglb".into(), 1), &cs);
        editor.edit(SliceEdit::Index(1), &cs);
        let partial = editor.plan(&cs).unwrap();
        assert_eq!(editor.domain(&cs).bounds(), Some((0, 1)));
        assert_eq!(
            partial.targets,
            [SliceTarget {
                id: "cloud".into(),
                axis: 0
            }]
        );
        assert!(editor.missing_groups(&cs).is_empty());
        editor.reconcile(&cs, Some(&partial));
        assert_eq!(editor.rows.len(), 2);
        assert_eq!(editor.rows[1].offset, 1);
        editor.edit(SliceEdit::Column(1), &cs);
        assert_eq!(editor.domain(&cs).bounds(), Some((0, 5)));
        editor.edit(SliceEdit::Index(5), &cs);
        let applied = editor.plan(&cs).unwrap();
        assert_eq!(applied.index, 5);
        assert_eq!(
            applied.targets.iter().map(|t| t.axis).collect::<Vec<_>>(),
            [1, 0]
        );
        editor.reconcile(&cs, Some(&applied));
        assert_eq!(
            (
                editor.active_bar().unwrap().column,
                editor.rows[1].offset,
                editor.active_bar().unwrap().index
            ),
            (1, 1, 5)
        );
        editor.edit(SliceEdit::Remove("tglb".into()), &cs);
        editor.edit(SliceEdit::Column(2), &cs);
        assert_eq!(editor.domain(&cs).bounds(), Some((0, 399_999)));
        editor.edit(SliceEdit::Column(3), &cs);
        assert!(editor.plan(&cs).is_none());
        editor.edit(SliceEdit::Clear, &cs);
        assert!(editor.rows.is_empty());
    }

    #[test]
    fn locked_and_unaligned_rows_stay_on_the_board_when_the_last_target_leaves() {
        let cs = [cloud(), group("tglb", vec![5, 8])];
        let mut editor = SliceEditor::default();
        editor.edit(SliceEdit::Add("cloud".into()), &cs);
        editor.edit(SliceEdit::Add("tglb".into()), &cs);
        editor.edit(SliceEdit::Offset("tglb".into(), 3), &cs);
        editor.edit(SliceEdit::Column(3), &cs); // Cloud's XYZ axis is locked.
        assert_eq!(editor.domain(&cs).bounds(), Some((5, 8)));
        editor.edit(SliceEdit::Index(7), &cs);
        let plan = editor.plan(&cs).unwrap();
        assert_eq!(
            plan.targets,
            [SliceTarget {
                id: "tglb".into(),
                axis: 0
            }]
        );
        assert_eq!(editor.missing_groups(&cs), [&cs[1]]);

        editor.edit(SliceEdit::Offset("tglb".into(), 0), &cs);
        assert!(editor.domain(&cs).bounds().is_none());
        assert!(editor.plan(&cs).is_none());
        assert!(editor.missing_groups(&cs).is_empty());
        for applied in [None, Some(&SlicePlan::default())] {
            editor.reconcile(&cs, applied);
            assert_eq!(
                (
                    editor.active_bar().unwrap().column,
                    editor.active_bar().unwrap().index,
                    editor.rows.len()
                ),
                (3, 7, 2)
            );
        }
        editor.edit(SliceEdit::Remove("cloud".into()), &cs);
        assert_eq!(editor.active_bar().unwrap().column, 3);
        assert!(editor.plan(&cs).is_none());
        editor.edit(SliceEdit::Offset("tglb".into(), 3), &cs);
        assert_eq!(editor.plan(&cs), Some(plan));
        editor.edit(SliceEdit::Clear, &cs);
        assert_eq!(
            (
                editor.active_bar().unwrap().column,
                editor.active_bar().unwrap().index
            ),
            (0, 0)
        );
    }

    #[test]
    fn sparse_and_disjoint_groups_allow_missing_frames_without_dropping_the_plan() {
        let cs = [
            group("frame", vec![4, 7, 40]),
            group("mesh", vec![2, 7, 22]),
            group("pose", vec![80, 81]),
        ];
        assert!(cs[0].has_key_gaps());
        assert!(!cs[2].has_key_gaps());
        let mut editor = SliceEditor::default();
        editor.edit(SliceEdit::Add("frame".into()), &cs);
        assert_eq!(editor.active_bar().unwrap().index, 4);
        editor.edit(SliceEdit::Add("mesh".into()), &cs);
        assert_eq!(editor.domain(&cs).bounds(), Some((2, 40)));
        assert_eq!(editor.active_bar().unwrap().index, 4);
        assert_eq!(editor.missing_groups(&cs), [&cs[1]]);
        editor.edit(SliceEdit::Add("pose".into()), &cs);
        assert_eq!(editor.domain(&cs).bounds(), Some((2, 81)));
        editor.edit(SliceEdit::Index(6), &cs);
        assert_eq!(editor.missing_groups(&cs), [&cs[0], &cs[1], &cs[2]]);
        let applied = editor.plan(&cs).unwrap();
        assert_eq!(applied.index, 6);
        assert_eq!(applied.targets.len(), 3);
        editor.reconcile(&cs, Some(&applied));
        assert_eq!(editor.rows.len(), 3);
        editor.edit(SliceEdit::Remove("pose".into()), &cs);
        editor.edit(SliceEdit::Index(7), &cs);
        assert!(editor.missing_groups(&cs).is_empty());
        assert_eq!(editor.plan(&cs).unwrap().index, 7);
    }

    #[test]
    fn dense_bounds_clip_the_key_range_and_block_an_empty_intersection() {
        let cs = [cloud(), group("late", vec![3, 4, 10])];
        let mut editor = SliceEditor::default();
        editor.edit(SliceEdit::Add("cloud".into()), &cs);
        editor.edit(SliceEdit::Add("late".into()), &cs);
        assert!(editor.domain(&cs).bounds().is_none());
        assert!(editor.plan(&cs).is_none());
        assert!(editor.missing_groups(&cs).is_empty());
        editor.edit(SliceEdit::Offset("late".into(), 1), &cs);
        editor.edit(SliceEdit::Column(1), &cs);
        assert_eq!(editor.domain(&cs).bounds(), Some((3, 5)));
        editor.edit(SliceEdit::Index(9), &cs);
        assert_eq!(editor.active_bar().unwrap().index, 5);
        assert_eq!(editor.missing_groups(&cs), [&cs[1]]);
        assert!(editor.plan(&cs).is_some());
    }

    #[test]
    fn bars_slice_independent_axes_and_keep_legacy_wire_format_for_one_bar() {
        let cs = [cloud(), group("tglb", vec![2, 5])];
        let mut e = SliceEditor::default();
        e.edit(SliceEdit::Add("cloud".into()), &cs);
        e.edit(SliceEdit::Index(1), &cs);
        e.edit(SliceEdit::AddBar, &cs);
        e.edit(SliceEdit::Add("tglb".into()), &cs);
        e.edit(SliceEdit::Index(4), &cs);
        let plan = e.plan(&cs).unwrap();
        assert_eq!(plan.index, 1);
        assert_eq!(plan.targets[0].axis, 0);
        assert_eq!(plan.extra_bars.len(), 1);
        assert_eq!(plan.extra_bars[0].index, 4);
        assert_eq!(plan.extra_bars[0].targets.len(), 2);
        assert_eq!(plan.extra_bars[0].targets[0].axis, 1);
        assert_eq!(e.missing_groups(&cs), [&cs[1]]);
        e.edit(SliceEdit::Column(0), &cs); // Select the existing handle.
        assert_eq!(e.active_id, Some(0));
        assert_eq!(e.bars.len(), 2);
        assert!(e.missing_groups(&cs).is_empty());
        e.reconcile(&cs, Some(&plan));
        e.edit(SliceEdit::RemoveBar(0), &cs);
        let one = e.plan(&cs).unwrap();
        assert_eq!(one.index, 4);
        assert_eq!(one.targets.len(), 2);
        let wire = serde_json::to_value(&one).unwrap();
        assert!(wire.get("extra_bars").is_none());
        assert_eq!(serde_json::from_value::<SlicePlan>(wire).unwrap(), one);
        e.reconcile(&cs, Some(&plan)); // Rejected request restores both handles.
        assert_eq!(e.plan(&cs), Some(plan.clone()));
        assert_eq!(e.active_id, Some(0));
        let mut fresh = SliceEditor::default();
        fresh.reconcile(&cs, Some(&plan));
        assert_eq!(fresh.plan(&cs), Some(plan));
    }

    #[test]
    fn five_slots_can_cross_and_be_reused_or_removed_entirely() {
        let cs = [cloud()];
        let mut e = SliceEditor::default();
        e.edit(SliceEdit::Add("cloud".into()), &cs);
        for _ in 0..7 {
            e.edit(SliceEdit::AddBar, &cs);
        }
        assert_eq!(e.bars.len(), MAX_SLICE_BARS);
        // Nearest free column to 4 is 5; 1..4 are occupied by other handles.
        e.edit(SliceEdit::MoveBar(0, 4), &cs);
        assert_eq!(e.active_bar().unwrap().column, 5);
        e.edit(SliceEdit::RemoveBar(2), &cs);
        e.edit(SliceEdit::AddBar, &cs);
        assert_eq!(e.active_id, Some(2));
        for id in 0..5 {
            e.edit(SliceEdit::RemoveBar(id), &cs);
        }
        assert!(e.plan(&cs).is_none());
        e.reconcile(&cs, None);
        assert!(e.bars.is_empty());
        assert_eq!(e.rows.len(), 1);
        e.edit(SliceEdit::Column(1), &cs);
        assert_eq!(e.bars.len(), 1);
        assert_eq!(e.plan(&cs).unwrap().targets[0].axis, 1);
    }

    #[test]
    fn slider_covers_all_u64_suffixes_without_overflow_or_losing_endpoints() {
        let cs = [group("frame", vec![0, u64::MAX])];
        let mut editor = SliceEditor::default();
        editor.edit(SliceEdit::Add("frame".into()), &cs);
        let domain = editor.domain(&cs);
        assert_eq!(domain.bounds(), Some((0, u64::MAX)));
        let max = domain.slider_max();
        for tick in [0, 1, max / 2, max - 1, max] {
            assert_eq!(domain.slider_position(domain.slider_index(tick)), tick);
        }
        assert_eq!(domain.slider_index(max), u64::MAX);
        editor.edit(SliceEdit::Index(u64::MAX - 1), &cs);
        assert_eq!(editor.active_bar().unwrap().index, u64::MAX - 1);
        assert_eq!(editor.missing_groups(&cs), [&cs[0]]);
        let narrow = SliceDomain(Some((u64::MAX - 5, u64::MAX)));
        assert_eq!(narrow.slider_index(2), u64::MAX - 3);
        assert_eq!(narrow.slider_position(u64::MAX - 3), 2);
        let singleton = SliceDomain(Some((u64::MAX, u64::MAX)));
        assert_eq!(singleton.slider_position(0), 0);
        assert_eq!(singleton.slider_index(0), u64::MAX);
    }
}
