use gpui_kit::component::progress::ProgressCircle;
use gpui_kit::prelude::*;
use gpui_kit::*;
use osserein_core::{Motion, Space};
use std::time::{Duration, Instant};

const APPEAR: Duration = Duration::from_millis(Motion::FAST);
const FINISH_HOLD: Duration = Duration::from_millis(Motion::BASE);
const DISAPPEAR: Duration = Duration::from_millis(Motion::SLOW);

struct Fade {
    shown_at: Instant,
    from: f32,
    hide_at: Option<Instant>,
}

impl Fade {
    fn opacity(&self, now: Instant) -> f32 {
        let entry = self.hide_at.map_or(now, |end| now.min(end));
        let incoming = easing(entry.saturating_duration_since(self.shown_at), APPEAR);
        let opacity = self.from + (1. - self.from) * incoming;
        let outgoing = self.hide_at.map_or(0., |at| {
            easing(now.saturating_duration_since(at), DISAPPEAR)
        });
        opacity * (1. - outgoing)
    }

    fn needs_frame(&self, now: Instant) -> bool {
        match self.hide_at {
            Some(at) => now < at + DISAPPEAR,
            None => now < self.shown_at + APPEAR,
        }
    }
}

fn easing(elapsed: Duration, duration: Duration) -> f32 {
    let t = (elapsed.as_secs_f32() / duration.as_secs_f32()).min(1.);
    t * t * (3. - 2. * t)
}

#[derive(Default)]
pub(super) struct RtProgress {
    percent: f32,
    complete: bool,
    fade: Option<Fade>,
}

impl RtProgress {
    pub(super) fn frame(&mut self, enabled: bool, samples: u32, target: u32) {
        self.update(enabled, samples, target, Instant::now());
    }

    fn update(&mut self, enabled: bool, samples: u32, target: u32, now: Instant) {
        // Moving the camera produces raster preview frames with no accumulated samples.
        if !enabled || samples == 0 || target == 0 {
            self.stop_at(now);
            return;
        }
        if self.complete && samples >= target {
            return;
        }
        self.percent = 100. * samples.min(target) as f32 / target as f32;
        let restart = self.fade.as_ref().is_none_or(|fade| fade.hide_at.is_some());
        if restart {
            self.fade = Some(Fade {
                shown_at: now,
                from: self.fade.as_ref().map_or(0., |fade| fade.opacity(now)),
                hide_at: None,
            });
        }
        self.complete = samples >= target;
        if self.complete
            && let Some(fade) = &mut self.fade
        {
            // A single-sample run can complete on its first frame. Let the ring
            // become fully visible before showing the completed arc and fading it.
            fade.hide_at = Some(now.max(fade.shown_at + APPEAR) + FINISH_HOLD);
        }
    }

    pub(super) fn stop(&mut self) {
        self.stop_at(Instant::now());
    }

    fn stop_at(&mut self, now: Instant) {
        self.complete = false;
        if let Some(fade) = &mut self.fade {
            fade.hide_at = Some(fade.hide_at.map_or(now, |at| at.min(now)));
        }
    }

    pub(super) fn overlay(&self, window: &Window, cx: &App) -> Option<AnyElement> {
        let fade = self.fade.as_ref()?;
        let now = Instant::now();
        let opacity = if cx.reduce_motion() {
            if fade.hide_at.is_some() {
                return None;
            }
            1.
        } else {
            if fade.needs_frame(now) {
                window.request_animation_frame();
            }
            fade.opacity(now)
        };
        if opacity <= 0. {
            return None;
        }
        Some(
            ProgressCircle::new("rt-sampling")
                .accessibility_label("Ray tracing progress")
                .value(self.percent)
                .absolute()
                .top(Space::LG)
                .right(Space::LG)
                .size(Space::XL)
                .opacity(opacity)
                .into_any_element(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::{APPEAR, DISAPPEAR, FINISH_HOLD, RtProgress};
    use std::time::Instant;

    #[test]
    fn single_sample_fades_in_and_out_once() {
        let start = Instant::now();
        let mut ring = RtProgress::default();
        ring.update(true, 1, 1, start);
        let gone = start + APPEAR + FINISH_HOLD + DISAPPEAR;
        ring.update(true, 1, 1, gone);
        let fade = ring.fade.as_ref().unwrap();
        assert_eq!(fade.opacity(start), 0.);
        assert_eq!(fade.opacity(start + APPEAR), 1.);
        assert_eq!(fade.opacity(gone), 0.);
        assert!(!fade.needs_frame(gone));
        assert_eq!(ring.percent, 100.);
    }

    #[test]
    fn preview_cancels_and_new_samples_reverse_the_fade() {
        let start = Instant::now();
        let mut ring = RtProgress::default();
        ring.update(true, 0, 16, start);
        assert!(ring.fade.is_none());
        ring.update(true, 8, 16, start);
        let stop = start + APPEAR;
        ring.update(true, 0, 16, stop);
        let restart = stop + DISAPPEAR / 2;
        let opacity = ring.fade.as_ref().unwrap().opacity(restart);
        assert!((0. ..1.).contains(&opacity));
        ring.update(true, 1, 32, restart);
        assert_eq!(ring.percent, 100. / 32.);
        let fade = ring.fade.as_ref().unwrap();
        assert_eq!(fade.opacity(restart), opacity);
        assert!(!fade.needs_frame(restart + APPEAR));
        ring.update(false, 12, 32, restart + APPEAR);
        assert_eq!(ring.fade.unwrap().opacity(restart + APPEAR + DISAPPEAR), 0.);
    }
}
