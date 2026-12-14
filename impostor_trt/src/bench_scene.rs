//! Scene mode stress test for the full benchmark: how many objects per distance band stay inside the frame budget.
//! One (band, count) measurement per GUI frame. The user's scene is saved first and loaded back afterwards.
use crate::session::Session;
use anyhow::Result;
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;
use unr_runtime::unr_script::builder::{Band, PopulateCfg};

const LIMIT_MS: f64 = 16.7;
const BANDS: [(&str, f64, f64); 3] = [("near", 2.0, 10.0), ("mid", 10.0, 40.0), ("far", 40.0, 150.0)];
const COUNTS: [usize; 8] = [3, 6, 12, 24, 48, 96, 192, 384];

pub struct SceneBench {
    dir: PathBuf,
    names: Vec<String>,
    /// 0..3 = one band alone, 3 = all bands together
    group: usize,
    count: usize,
    frame: usize,
    budget: (usize, f64),
}

impl SceneBench {
    pub fn new(s: &mut Session, dir: PathBuf) -> Result<Self> {
        let val = |n: &String| s.meta.split.get(n).map_or(false, |x| x == "VAL");
        let names: Vec<String> = s.names.iter().find(|n| val(n)).into_iter().chain(s.names.iter().find(|n| !val(n))).cloned().collect();
        s.enter_scene()?;
        std::fs::create_dir_all(dir.join("scene"))?;
        s.save_scene(&dir.join("scene").join("before.uscn"))?;
        std::fs::write(dir.join("scene.csv"), "frame,band,requested,placed,drawn,moving_mean_ms,moving_p95_ms,static_mean_ms,limit_ms\n")?;
        let budget = (s.scene.sprite_budget as usize, s.scene.frame_ms_target as f64);
        Ok(Self { dir, names, group: 0, count: 0, frame: 0, budget })
    }

    pub fn label(&self) -> String {
        let band = BANDS.get(self.group).map_or("all bands", |b| b.0);
        format!("Scene stress test: {band}, {} objects", COUNTS[self.count])
    }

    /// Returns true when finished (the caller then calls `restore`).
    pub fn step(&mut self, s: &mut Session) -> Result<bool> {
        let _ = s.flush()?;
        let n = COUNTS[self.count];
        let mut cfg: PopulateCfg = s.populate.clone();
        cfg.bands = BANDS
            .iter()
            .enumerate()
            .filter(|(i, _)| self.group == 3 || *i == self.group)
            .map(|(_, b)| Band { label: b.0.to_string(), count: if self.group == 3 { n / 3 } else { n }, min_m: b.1 as _, max_m: b.2 as _ })
            .collect();
        cfg.arc_deg = 60.0; // in front of the camera, so that what is placed is also seen
        cfg.clear_first = true;
        cfg.seed = 1234;
        s.engine.reset_player();
        let placed = s.populate_with(&cfg, &self.names)?;
        s.scene.frame_ms_target = 0.0; // no cap: stale sprites would hide the real cost
        s.scene.sprite_budget = 0;

        // worst case: every sprite needs a new network pass every frame (as when everything moves)
        let moving = time_frames(s, true)?;
        let still = time_frames(s, false)?;
        let drawn: usize = s.last_info.split_whitespace().next().and_then(|x| x.parse().ok()).unwrap_or(0);
        if let Some(sh) = still.1 {
            let mut f = std::fs::File::create(self.dir.join("scene").join(format!("{:03}.ppm", self.frame)))?;
            write!(f, "P6\n{} {}\n255\n", sh.w, sh.h)?;
            let rgb: Vec<u8> = sh.pixels.iter().flat_map(|p| [(*p >> 16) as u8, (*p >> 8) as u8, *p as u8]).collect();
            f.write_all(&rgb)?;
        }
        let mut ms = moving.0;
        ms.sort_by(f64::total_cmp);
        let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len().max(1) as f64;
        let p95 = ms[(ms.len() - 1) * 95 / 100];
        let band = BANDS.get(self.group).map_or("all", |b| b.0);
        let mut csv = std::fs::OpenOptions::new().append(true).open(self.dir.join("scene.csv"))?;
        writeln!(csv, "{},{band},{n},{placed},{drawn},{:.3},{p95:.3},{:.3},{LIMIT_MS}", self.frame, mean(&ms), mean(&still.0))?;

        self.frame += 1;
        self.count += 1;
        // go on to the next band once this one is far over budget, stops fitting, or is at the last count
        if self.count == COUNTS.len() || p95 > 2.0 * LIMIT_MS || placed < n / 2 {
            self.count = 0;
            self.group += 1;
        }
        Ok(self.group > 3)
    }

    pub fn restore(&self, s: &mut Session) -> Result<()> {
        let _ = s.flush()?;
        s.scene.sprite_budget = self.budget.0 as _;
        s.scene.frame_ms_target = self.budget.1 as _;
        s.load_scene(&self.dir.join("scene").join("before.uscn"))?;
        s.exit_scene()
    }
}

/// Frame times (ms) of 40 frames after 8 warm-up frames, and the last image.
fn time_frames(s: &mut Session, invalidate: bool) -> Result<(Vec<f64>, Option<crate::session::Shown>)> {
    let (mut ms, mut last) = (Vec::with_capacity(40), None);
    for i in 0..48 {
        if invalidate {
            s.scene.sprites = Default::default();
        }
        let t = Instant::now();
        let shown = s.render_scene(1280, 720)?;
        if i >= 8 {
            ms.push(t.elapsed().as_secs_f64() * 1e3);
        }
        last = shown.or(last);
    }
    Ok((ms, last))
}
