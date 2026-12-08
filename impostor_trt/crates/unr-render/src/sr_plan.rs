//! Per-asset DLSS Super Resolution planning (pure logic: no GPU, no DLSS, unit-tested).
//!
//! Rule: an object gets super resolution only when its sprite needs MORE pixels than the highest native network resolution
//! (the LOD ladder's cap). That is exactly the case in which `scene::pick_res` falls through to `top` and the sprite would
//! otherwise be magnified by plain bilinear filtering. Objects the network can render natively never go through DLSS.
//!
//! * render resolution = the ladder cap (best native quality, no extra network cost)
//! * output size       = the pixels the sprite frame covers on screen, capped at `max_ratio` x the cap (DLSS tops out at
//!                       3x per axis, "ultra performance"); anything beyond is magnified by the existing sprite sampler
//! * hysteresis        = an object enters SR above `enter_ratio` and leaves below `exit_ratio`, so one hovering at the
//!                       threshold does not flip every frame (every flip resets the DLSS history = visible shimmer)
//! * budget            = at most `max_objects` objects use SR per frame, the nearest ones (each is its own DLSS viewport)
use std::collections::HashSet;
use unr_gpu::pipeline::scene_gpu::SrMode;

/// `true` when this build can hand SR objects to the DLSS runner (`dlss::sr`, Windows + `--features dlss`). The scene renderer
/// (`pipeline::scene_gpu`) then renders those objects with a jittered sprite camera every frame, upscales them with DLSS and
/// composites the result; at run time that still needs the Streamline DLLs and an RTX GPU (see `Session::sr_error`). `false`: the
/// planner only REPORTS which objects would use super resolution (the GUI shows it) and every object is drawn with the plain sprite path.
pub const RENDERER_CONNECTED: bool = cfg!(all(feature = "dlss", windows));

#[derive(Clone, Copy, Debug)]
pub struct SrCfg {
    pub enabled: bool,
    pub max_objects: usize,
    /// start SR when needed_px / native_cap exceeds this
    pub enter_ratio: f64,
    /// keep SR while the ratio stays above this (< enter_ratio)
    pub exit_ratio: f64,
    /// largest DLSS upscale factor per axis
    pub max_ratio: f64,
}

impl Default for SrCfg {
    fn default() -> Self {
        Self { enabled: false, max_objects: 4, enter_ratio: 1.15, exit_ratio: 1.05, max_ratio: 3.0 }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SrJob {
    /// network resolution the object is rendered at (= the native cap)
    pub render_res: usize,
    /// side of the upscaled sprite
    pub out_px: usize,
    /// out_px / render_res
    pub ratio: f64,
}

/// Plans one object. `list` = the LOD ladder (ascending, last = native cap), `span_px` = the sprite frame's size on screen,
/// `lod_scale` = network pixels per screen pixel (same meaning as in `pick_res`), `was_sr` = it used SR last frame.
pub fn plan_object(list: &[usize], span_px: f64, lod_scale: f64, cfg: &SrCfg, was_sr: bool) -> Option<SrJob> {
    if !cfg.enabled {
        return None;
    }
    let top = *list.last()?;
    if top == 0 || !span_px.is_finite() {
        return None;
    }
    let need = span_px * lod_scale;
    let ratio = need / top as f64;
    let threshold = if was_sr { cfg.exit_ratio } else { cfg.enter_ratio };
    if !(ratio > threshold) {
        return None;
    }
    // The output size is rounded UP to a quarter of the native cap: a DLSS viewport (history, VRAM) is re-created whenever its sizes
    // change, so a size that followed the object's size pixel by pixel while you walk would throw the history away every frame.
    Some(job(top, need, cfg))
}

/// The SR job of an object that needs `need` network pixels (side) when the native cap is `top`: rendered at the cap, upscaled to
/// `need` rounded up to a step, but never below the cap itself (1x = DLAA) nor above `max_ratio` times it.
fn job(top: usize, need: f64, cfg: &SrCfg) -> SrJob {
    let step = (top / 4).max(8);
    let want = ((need / step as f64).ceil() as usize).max(1) * step;
    let out = want.min((top as f64 * cfg.max_ratio).floor() as usize).max(top);
    SrJob { render_res: top, out_px: out, ratio: out as f64 / top as f64 }
}

/// `plan_object`, honouring the object's own SR policy (`RenderPolicy::sr`): `Off` never, `Auto` as planned, `Force` even when native
/// resolution would do (it is then DLAA, or a mild upscale). `Force` still needs DLSS switched on and a finite sprite size.
pub fn plan_object_mode(list: &[usize], span_px: f64, lod_scale: f64, cfg: &SrCfg, was_sr: bool, mode: SrMode) -> Option<SrJob> {
    match mode {
        SrMode::Off => None,
        SrMode::Auto => plan_object(list, span_px, lod_scale, cfg, was_sr),
        SrMode::Force => {
            if !cfg.enabled || !span_px.is_finite() {
                return None;
            }
            let top = *list.last()?;
            (top != 0).then(|| job(top, span_px * lod_scale, cfg))
        }
    }
}

/// Remembers which objects used SR last frame (keyed by whatever stable id the caller has) and applies the budget.
#[derive(Default)]
pub struct SrTracker {
    active: HashSet<u64>,
}

impl SrTracker {
    pub fn was_sr(&self, key: u64) -> bool {
        self.active.contains(&key)
    }

    /// `cands` = (key, scene depth, job) for every object that wants SR. Keeps the `max_objects` nearest, remembers them for
    /// the next frame and returns their keys. Objects that lose their slot fall back to the plain sprite path.
    pub fn select(&mut self, mut cands: Vec<(u64, f64, SrJob)>, cfg: &SrCfg) -> Vec<(u64, SrJob)> {
        cands.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
        cands.truncate(cfg.max_objects);
        self.active = cands.iter().map(|c| c.0).collect();
        cands.into_iter().map(|c| (c.0, c.2)).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const LADDER: [usize; 5] = [64, 96, 128, 192, 256];
    fn on() -> SrCfg {
        SrCfg { enabled: true, ..Default::default() }
    }

    #[test]
    fn native_sizes_never_use_sr() {
        for span in [10.0, 64.0, 200.0, 256.0, 280.0] {
            assert_eq!(plan_object(&LADDER, span, 1.0, &on(), false), None, "span {span}");
        }
    }
    #[test]
    fn disabled_or_empty_ladder_is_off() {
        assert_eq!(plan_object(&LADDER, 900.0, 1.0, &SrCfg::default(), false), None);
        assert_eq!(plan_object(&[], 900.0, 1.0, &on(), false), None);
    }
    #[test]
    fn above_the_cap_renders_native_and_upscales() {
        let j = plan_object(&LADDER, 512.0, 1.0, &on(), false).unwrap();
        assert_eq!((j.render_res, j.out_px), (256, 512));
        assert!((j.ratio - 2.0).abs() < 1e-9);
    }
    #[test]
    fn upscale_is_capped_at_three_x() {
        let j = plan_object(&LADDER, 2000.0, 1.0, &on(), false).unwrap();
        assert_eq!((j.render_res, j.out_px), (256, 768));
    }
    #[test]
    fn hysteresis_between_exit_and_enter() {
        let span = 256.0 * 1.10; // between exit (1.05) and enter (1.15)
        assert_eq!(plan_object(&LADDER, span, 1.0, &on(), false), None);
        assert!(plan_object(&LADDER, span, 1.0, &on(), true).is_some());
        assert_eq!(plan_object(&LADDER, 256.0 * 1.02, 1.0, &on(), true), None);
    }
    #[test]
    fn lod_scale_shifts_the_threshold() {
        // half a network pixel per screen pixel: a 400 px sprite only needs 200 px, native
        assert_eq!(plan_object(&LADDER, 400.0, 0.5, &on(), false), None);
        assert!(plan_object(&LADDER, 700.0, 0.5, &on(), false).is_some());
    }
    #[test]
    fn output_size_moves_in_steps_not_pixel_by_pixel() {
        // a DLSS viewport is re-created when its size changes: walking toward an object must not do that every frame
        let sizes: Vec<usize> = (0..40).map(|i| plan_object(&LADDER, 400.0 + i as f64, 1.0, &on(), true).unwrap().out_px).collect();
        let mut distinct = sizes.clone();
        distinct.dedup();
        assert!(distinct.len() <= 2, "{sizes:?}");
        assert!(sizes.iter().all(|s| s % 64 == 0 && *s >= 256));
    }
    #[test]
    fn the_object_policy_overrides_the_planner() {
        // 100 px sprite: native, so Auto says no; Force still plans a job (1x = DLAA at the cap), Off never does
        assert_eq!(plan_object_mode(&LADDER, 100.0, 1.0, &on(), false, SrMode::Auto), None);
        let forced = plan_object_mode(&LADDER, 100.0, 1.0, &on(), false, SrMode::Force).unwrap();
        assert_eq!((forced.render_res, forced.out_px), (256, 256));
        // a huge sprite that Auto would upscale 3x: Off refuses, Force plans the same job as Auto
        assert_eq!(plan_object_mode(&LADDER, 2000.0, 1.0, &on(), false, SrMode::Off), None);
        assert_eq!(plan_object_mode(&LADDER, 2000.0, 1.0, &on(), false, SrMode::Force), plan_object(&LADDER, 2000.0, 1.0, &on(), false));
        // Force does not switch DLSS on by itself
        assert_eq!(plan_object_mode(&LADDER, 100.0, 1.0, &SrCfg::default(), false, SrMode::Force), None);
        assert_eq!(plan_object_mode(&[], 100.0, 1.0, &on(), false, SrMode::Force), None);
    }
    #[test]
    fn budget_keeps_the_nearest_objects() {
        let cfg = SrCfg { max_objects: 2, ..on() };
        let job = plan_object(&LADDER, 600.0, 1.0, &cfg, false).unwrap();
        let mut t = SrTracker::default();
        let sel = t.select(vec![(1, 9.0, job), (2, 1.0, job), (3, 4.0, job)], &cfg);
        assert_eq!(sel.iter().map(|s| s.0).collect::<Vec<_>>(), vec![2, 3]);
        assert!(t.was_sr(2) && t.was_sr(3) && !t.was_sr(1));
    }
}
