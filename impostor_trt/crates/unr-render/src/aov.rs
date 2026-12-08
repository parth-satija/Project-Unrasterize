//! AOV / debug views (doc 03 section 5). Pure CPU.
//!
//! The views that come straight from the frame plan are painted here, on the read-back image of the frame they belong to:
//!
//! * `LodResolution`: heat map of the network resolution of each object (32 px blue ... 512 px red)
//! * `Stale`: objects whose sprite ran the network this frame (red) against reused ones (green outline only)
//! * `SpriteSlot`: one colour per sprite-cache slot
//! * `Overdraw`: how many sprite frames cover each pixel (1 blue, 2 green, 3 yellow, 4 or more red)
//!
//! They are drawn per sprite FRAME (the screen rectangle the object's sprite can cover), not per silhouette: the silhouette is only
//! known on the GPU. `Normal`, `Depth` and `Alpha` need the sprite buffers and the scene z, so they are GPU views: the composite pass
//! draws them instead of the lit picture (`Aov::gpu`, `ScenePass::Aov`) and nothing is painted on the CPU. The `builtin:aov` pass of a
//! graph selects the view (`view "lod"`), and a script switches it at run time with `engine().render().set_aov("lod")`.
use unr_gpu::pipeline::scene_gpu::{GpuAov, SceneFrame};

/// A debug view of the scene.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum Aov {
    /// the normal picture
    #[default]
    Beauty,
    LodResolution,
    Stale,
    SpriteSlot,
    Overdraw,
    /// GPU view: the surface normal in world space
    Normal,
    /// GPU view: the scene z-depth as a palette, near = bright
    Depth,
    /// GPU view: the sprite alpha as grey
    Alpha,
}

impl Aov {
    /// Every view that can be shown.
    pub const ALL: [Aov; 8] = [Aov::Beauty, Aov::LodResolution, Aov::Stale, Aov::SpriteSlot, Aov::Overdraw, Aov::Normal, Aov::Depth, Aov::Alpha];

    /// The name used in graphs and scripts.
    pub fn name(self) -> &'static str {
        match self {
            Aov::Beauty => "beauty",
            Aov::LodResolution => "lod",
            Aov::Stale => "stale",
            Aov::SpriteSlot => "slot",
            Aov::Overdraw => "overdraw",
            Aov::Normal => "normal",
            Aov::Depth => "depth",
            Aov::Alpha => "alpha",
        }
    }

    /// The name shown in a UI.
    pub fn label(self) -> &'static str {
        match self {
            Aov::Beauty => "Beauty",
            Aov::LodResolution => "LOD resolution",
            Aov::Stale => "Re-rendered sprites",
            Aov::SpriteSlot => "Sprite slots",
            Aov::Overdraw => "Overdraw",
            Aov::Normal => "Normals",
            Aov::Depth => "Depth",
            Aov::Alpha => "Alpha",
        }
    }

    /// The GPU view that draws this one (`None` for the views that are painted on the CPU, and for `Beauty`).
    pub fn gpu(self) -> Option<GpuAov> {
        match self {
            Aov::Normal => Some(GpuAov::Normal),
            Aov::Depth => Some(GpuAov::Depth),
            Aov::Alpha => Some(GpuAov::Alpha),
            _ => None,
        }
    }

    /// A view by name (case does not matter; the longer spellings of doc 03 work too).
    pub fn parse(s: &str) -> Result<Aov, String> {
        let known = || Aov::ALL.iter().map(|a| a.name()).collect::<Vec<_>>().join(", ");
        let norm = s.to_ascii_lowercase().replace(|c| c == '_' || c == ' ', "-");
        match norm.as_str() {
            "beauty" => Ok(Aov::Beauty),
            "lod" | "lod-resolution" => Ok(Aov::LodResolution),
            "stale" => Ok(Aov::Stale),
            "slot" | "sprite-slot" => Ok(Aov::SpriteSlot),
            "overdraw" => Ok(Aov::Overdraw),
            "normal" | "normals" => Ok(Aov::Normal),
            "depth" => Ok(Aov::Depth),
            "alpha" => Ok(Aov::Alpha),
            _ => Err(format!("unknown view \"{s}\" (known: {})", known())),
        }
    }
}

/// What the overlay needs to know about one drawn object.
#[derive(Clone, Debug, PartialEq)]
pub struct Item {
    /// screen rectangle [x0, y0, x1, y1) of the sprite frame
    pub rect: [i32; 4],
    /// network resolution
    pub res: usize,
    /// sprite cache slot
    pub slot: usize,
    /// the network ran for it this frame
    pub rendered: bool,
}

/// The plan of one frame, kept until its image comes back from the GPU (frames are pipelined, so the image of frame N is shown while
/// frame N+1 is being planned).
#[derive(Clone, Debug)]
pub struct Overlay {
    pub aov: Aov,
    pub w: u32,
    pub h: u32,
    pub items: Vec<Item>,
}

impl Overlay {
    /// The overlay of a planned frame; `None` for `Beauty` and for the GPU views (nothing to paint on the CPU).
    pub fn plan(aov: Aov, f: &SceneFrame) -> Option<Overlay> {
        (aov != Aov::Beauty && aov.gpu().is_none()).then(|| Overlay {
            aov,
            w: f.w,
            h: f.h,
            items: f.objs.iter().map(|o| Item { rect: o.rect, res: o.res, slot: o.slot, rendered: !o.reuse }).collect(),
        })
    }

    /// Paints the view onto the frame's pixels (packed 0x00RRGGBB, `w * h` of them, row by row).
    pub fn paint(&self, pixels: &mut [u32]) {
        let (w, h) = (self.w as usize, self.h as usize);
        if w == 0 || h == 0 || pixels.len() < w * h {
            return;
        }
        match self.aov {
            Aov::Beauty => {}
            // GPU views: already drawn by the composite pass
            Aov::Normal | Aov::Depth | Aov::Alpha => {}
            Aov::Overdraw => {
                let mut count = vec![0u8; w * h];
                for it in &self.items {
                    each_pixel(it.rect, w, h, |i| count[i] = count[i].saturating_add(1));
                }
                for (i, &c) in count.iter().enumerate() {
                    if c > 0 {
                        pixels[i] = blend(pixels[i], overdraw_colour(c), 0.55);
                    }
                }
            }
            _ => {
                for it in &self.items {
                    let (fill, alpha, edge) = match self.aov {
                        Aov::LodResolution => {
                            let c = heat(((it.res.max(1) as f32).log2() - 5.0) / 4.0);
                            (c, 0.35, c)
                        }
                        Aov::Stale if it.rendered => ([255, 60, 60], 0.35, [255, 60, 60]),
                        Aov::Stale => ([0, 0, 0], 0.0, [60, 220, 90]),
                        _ => {
                            let c = hsv(((it.slot % 4096) as f32 * 0.618_034).fract());
                            (c, 0.30, c)
                        }
                    };
                    if alpha > 0.0 {
                        each_pixel(it.rect, w, h, |i| pixels[i] = blend(pixels[i], fill, alpha));
                    }
                    outline(it.rect, w, h, |i| pixels[i] = pack(edge));
                }
            }
        }
    }
}

fn clamp_rect(r: [i32; 4], w: usize, h: usize) -> Option<(usize, usize, usize, usize)> {
    let x0 = r[0].clamp(0, w as i32) as usize;
    let y0 = r[1].clamp(0, h as i32) as usize;
    let x1 = r[2].clamp(0, w as i32) as usize;
    let y1 = r[3].clamp(0, h as i32) as usize;
    (x1 > x0 && y1 > y0).then_some((x0, y0, x1, y1))
}

fn each_pixel(r: [i32; 4], w: usize, h: usize, mut f: impl FnMut(usize)) {
    let Some((x0, y0, x1, y1)) = clamp_rect(r, w, h) else { return };
    for y in y0..y1 {
        for x in x0..x1 {
            f(y * w + x);
        }
    }
}

/// The one-pixel border of the (clamped) rectangle.
fn outline(r: [i32; 4], w: usize, h: usize, mut f: impl FnMut(usize)) {
    let Some((x0, y0, x1, y1)) = clamp_rect(r, w, h) else { return };
    for x in x0..x1 {
        f(y0 * w + x);
        f((y1 - 1) * w + x);
    }
    for y in y0..y1 {
        f(y * w + x0);
        f(y * w + x1 - 1);
    }
}

fn pack(c: [u8; 3]) -> u32 {
    ((c[0] as u32) << 16) | ((c[1] as u32) << 8) | c[2] as u32
}

/// `px` with `c` blended over it at opacity `a` (the top byte is kept).
fn blend(px: u32, c: [u8; 3], a: f32) -> u32 {
    let mix = |old: u32, new: u8| (old as f32 * (1.0 - a) + new as f32 * a).round() as u32;
    (px & 0xFF00_0000) | (mix((px >> 16) & 255, c[0]) << 16) | (mix((px >> 8) & 255, c[1]) << 8) | mix(px & 255, c[2])
}

/// blue (0) - cyan - green - yellow - red (1)
fn heat(t: f32) -> [u8; 3] {
    const STOPS: [[f32; 3]; 5] = [[0.0, 0.0, 255.0], [0.0, 255.0, 255.0], [0.0, 255.0, 0.0], [255.0, 255.0, 0.0], [255.0, 0.0, 0.0]];
    let x = t.clamp(0.0, 1.0) * 4.0;
    let i = (x.floor() as usize).min(3);
    let f = x - i as f32;
    let c = |k: usize| (STOPS[i][k] + (STOPS[i + 1][k] - STOPS[i][k]) * f).round() as u8;
    [c(0), c(1), c(2)]
}

fn overdraw_colour(count: u8) -> [u8; 3] {
    match count {
        1 => [0, 0, 255],
        2 => [0, 255, 0],
        3 => [255, 255, 0],
        _ => [255, 0, 0],
    }
}

/// Fully saturated colour of hue `h` in [0, 1).
fn hsv(h: f32) -> [u8; 3] {
    let x = h.fract() * 6.0;
    let f = x - x.floor();
    let (r, g, b) = match x.floor() as i32 {
        0 => (1.0, f, 0.0),
        1 => (1.0 - f, 1.0, 0.0),
        2 => (0.0, 1.0, f),
        3 => (0.0, 1.0 - f, 1.0),
        4 => (f, 0.0, 1.0),
        _ => (1.0, 0.0, 1.0 - f),
    };
    [(r * 255.0).round() as u8, (g * 255.0).round() as u8, (b * 255.0).round() as u8]
}

#[cfg(test)]
mod tests {
    use super::*;

    const W: usize = 16;
    const H: usize = 8;

    fn overlay(aov: Aov, items: Vec<Item>) -> Overlay {
        Overlay { aov, w: W as u32, h: H as u32, items }
    }
    fn item(rect: [i32; 4], res: usize, slot: usize, rendered: bool) -> Item {
        Item { rect, res, slot, rendered }
    }
    fn black() -> Vec<u32> {
        vec![0; W * H]
    }
    fn at(p: &[u32], x: usize, y: usize) -> u32 {
        p[y * W + x]
    }

    #[test]
    fn views_parse_by_name_and_the_gpu_ones_are_marked() {
        for a in Aov::ALL {
            assert_eq!(Aov::parse(a.name()).unwrap(), a);
        }
        assert_eq!(Aov::parse("LOD_Resolution").unwrap(), Aov::LodResolution);
        assert_eq!(Aov::parse("Sprite Slot").unwrap(), Aov::SpriteSlot);
        assert_eq!(Aov::parse("Normals").unwrap(), Aov::Normal);
        for (a, g) in [(Aov::Normal, GpuAov::Normal), (Aov::Depth, GpuAov::Depth), (Aov::Alpha, GpuAov::Alpha)] {
            assert_eq!(a.gpu(), Some(g));
        }
        assert!(Aov::ALL.iter().filter(|a| a.gpu().is_none()).count() == 5, "beauty and the four plan views are not GPU views");
        assert!(Aov::parse("sepia").unwrap_err().contains("known"));
    }

    #[test]
    fn gpu_views_paint_nothing_on_the_cpu() {
        let mut p = black();
        for a in [Aov::Normal, Aov::Depth, Aov::Alpha] {
            overlay(a, vec![item([2, 2, 10, 6], 64, 0, true)]).paint(&mut p);
        }
        assert_eq!(p, black());
    }

    #[test]
    fn beauty_and_an_empty_plan_change_nothing() {
        let mut p = black();
        overlay(Aov::Beauty, vec![item([2, 2, 10, 6], 64, 0, true)]).paint(&mut p);
        overlay(Aov::LodResolution, vec![]).paint(&mut p);
        assert_eq!(p, black());
    }

    #[test]
    fn lod_resolution_is_a_heat_map_inside_the_sprite_frame_only() {
        let mut p = black();
        overlay(Aov::LodResolution, vec![item([2, 2, 10, 6], 32, 0, true)]).paint(&mut p);
        assert_eq!(at(&p, 2, 2), 0x0000FF, "the border is the opaque heat colour (32 px = blue)");
        assert_eq!(at(&p, 5, 4), 0x000059, "the inside is that colour blended over the picture at 35%");
        assert_eq!(at(&p, 0, 0), 0);
        assert_eq!(at(&p, 10, 6), 0, "the rectangle is half open");
        // bigger network resolution, hotter colour
        let (mut a, mut b) = (black(), black());
        overlay(Aov::LodResolution, vec![item([2, 2, 10, 6], 64, 0, true)]).paint(&mut a);
        overlay(Aov::LodResolution, vec![item([2, 2, 10, 6], 512, 0, true)]).paint(&mut b);
        assert_eq!(at(&b, 2, 2), 0xFF0000, "512 px = red");
        assert_ne!(at(&a, 2, 2), at(&b, 2, 2));
    }

    #[test]
    fn stale_shows_re_rendered_sprites_filled_and_reused_ones_as_an_outline() {
        let mut p = black();
        overlay(Aov::Stale, vec![item([1, 1, 6, 6], 64, 0, true), item([8, 1, 14, 6], 64, 1, false)]).paint(&mut p);
        assert_ne!(at(&p, 3, 3), 0, "re-rendered: filled");
        assert_eq!(at(&p, 10, 3), 0, "reused: the inside is left alone");
        assert_eq!(at(&p, 8, 1), 0x3CDC5A, "reused: green outline");
    }

    #[test]
    fn overdraw_counts_covering_sprite_frames() {
        let mut p = black();
        overlay(Aov::Overdraw, vec![item([1, 1, 7, 6], 64, 0, true), item([4, 2, 12, 7], 64, 1, true)]).paint(&mut p);
        assert_eq!(at(&p, 2, 2), 0x00008C, "one frame: blue at 55%");
        assert_eq!(at(&p, 5, 3), 0x008C00, "two frames: green at 55%");
        assert_eq!(at(&p, 14, 0), 0);
    }

    #[test]
    fn slots_get_different_colours_and_a_rectangle_off_screen_is_harmless() {
        let (mut a, mut b) = (black(), black());
        overlay(Aov::SpriteSlot, vec![item([1, 1, 6, 6], 64, 0, true)]).paint(&mut a);
        overlay(Aov::SpriteSlot, vec![item([1, 1, 6, 6], 64, 1, true)]).paint(&mut b);
        assert_ne!(at(&a, 3, 3), at(&b, 3, 3));
        let mut p = black();
        overlay(Aov::SpriteSlot, vec![item([-50, -50, -10, -10], 64, 0, true), item([100, 100, 200, 200], 64, 0, true), item([5, 5, 5, 9], 64, 0, true)]).paint(&mut p);
        assert_eq!(p, black());
        // a rectangle that sticks out is clipped, not skipped
        overlay(Aov::SpriteSlot, vec![item([-3, -3, 4, 4], 64, 0, true)]).paint(&mut p);
        assert_ne!(at(&p, 0, 0), 0);
        // a frame that is smaller than the overlay says it is: nothing is touched
        let mut short = vec![0u32; 4];
        overlay(Aov::SpriteSlot, vec![item([0, 0, 4, 4], 64, 0, true)]).paint(&mut short);
        assert_eq!(short, vec![0; 4]);
    }
}
