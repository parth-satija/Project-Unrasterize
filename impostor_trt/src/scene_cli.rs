//! `impostor_trt scene ...`: the command line behind the `.uscn` format (doc 02, section 5).
//!
//! ```text
//! scene validate   scenes/forest.uscn            parse, resolve refs, check components / assets, run the scatter generators
//! scene fmt        scenes/forest.uscn            canonical indentation, comments untouched (--check: only report)
//! scene diff       a.uscn b.uscn                 semantic diff by uid, not by text
//! scene bake       scenes/forest.uscn            replace scatter generators by the instances they make
//! scene import-json scene.json -o forest.uscn    one-way migration of the old format
//! ```
//!
//! Scatter needs the extents of the assets. Without `--engine` the tools assume the default extent (and say so); with it they read
//! the real ones from the baked assets, exactly like the app does.
use crate::{asset, pipeline};
use anyhow::{anyhow, bail, Context, Result};
use clap::{Args, Subcommand};
use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use unr_assets::asset::Bounds;
use unr_scene::scatter::{AssetCatalog, DefaultCatalog};
use unr_scene::{tools, SceneLoader};
use unr_script::ScriptRegistry;
use unr_world::components::{Light, NeuralSprite, Scripts};

#[derive(Subcommand)]
pub enum SceneCmd {
    /// Check a scene: it parses, components and fields are valid, names / uids / references resolve, generators run, assets exist
    Validate(ValidateArgs),
    /// Re-indent a scene file (comments, values and everything else stay as written)
    Fmt(FmtArgs),
    /// What differs between two scenes (matched by uid)
    Diff(DiffArgs),
    /// Replace every scatter generator by the explicit instances it produces (same seed, same arrangement)
    Bake(BakeArgs),
    /// Convert an old scene.json to a .uscn (entities are called obj_<i> / light_<i>)
    ImportJson(ImportArgs),
}

/// Where the assets are, for the commands that need their names or extents.
#[derive(Args, Clone)]
pub struct CatalogArgs {
    /// folder with the baked assets (.gzc); lets `validate` report assets that do not exist
    #[arg(long, default_value = "../gpu_cache")]
    cache_dir: PathBuf,
    #[arg(long, default_value = "../assets2")]
    data_root: PathBuf,
    #[arg(long, default_value = "../runs/impostor/calib_cache")]
    calib_dir: PathBuf,
    /// an engine of the model the scene is for (its meta gives the source resolution and field of view). With it scatter uses the
    /// REAL extents of the assets; without it a default extent is assumed
    #[arg(long)]
    engine: Option<PathBuf>,
}

#[derive(Args)]
pub struct ValidateArgs {
    file: PathBuf,
    #[command(flatten)]
    catalog: CatalogArgs,
    /// keep unknown components as opaque data instead of failing
    #[arg(long)]
    lenient: bool,
    /// exit with an error when there are warnings
    #[arg(long)]
    deny_warnings: bool,
}

#[derive(Args)]
pub struct FmtArgs {
    file: PathBuf,
    /// do not write anything; fail when the file is not formatted
    #[arg(long)]
    check: bool,
    /// print the formatted text instead of rewriting the file
    #[arg(long)]
    stdout: bool,
}

#[derive(Args)]
pub struct DiffArgs {
    a: PathBuf,
    b: PathBuf,
    /// exit with an error when the scenes differ
    #[arg(long)]
    exit_code: bool,
}

#[derive(Args)]
pub struct BakeArgs {
    file: PathBuf,
    #[command(flatten)]
    catalog: CatalogArgs,
    /// write here instead of rewriting the file
    #[arg(short, long)]
    out: Option<PathBuf>,
    #[arg(long)]
    lenient: bool,
}

#[derive(Args)]
pub struct ImportArgs {
    /// the old scene.json
    json: PathBuf,
    /// the .uscn to write (default: next to the json)
    #[arg(short, long)]
    out: Option<PathBuf>,
    /// the scene's name (default: the output file's name)
    #[arg(long)]
    name: Option<String>,
    /// overwrite the output when it exists
    #[arg(long)]
    force: bool,
}

pub fn run(cmd: SceneCmd) -> Result<()> {
    match cmd {
        SceneCmd::Validate(a) => validate(a),
        SceneCmd::Fmt(a) => fmt(a),
        SceneCmd::Diff(a) => diff(a),
        SceneCmd::Bake(a) => bake(a),
        SceneCmd::ImportJson(a) => import_json(a),
    }
}

fn read(path: &Path) -> Result<String> {
    std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))
}

fn loader(lenient: bool) -> SceneLoader {
    let mut l = SceneLoader::new();
    l.lenient = lenient;
    l
}

/// The assets of the data folders as the scene tools see them.
struct CliCatalog {
    /// asset names in the cache folder; `None` = no cache folder, so every asset is assumed to exist
    names: Option<HashSet<String>>,
    /// how to load real extents: (folders, source resolution, field of view)
    real: Option<(PathBuf, PathBuf, PathBuf, usize, f64)>,
    cache: RefCell<HashMap<String, Option<Bounds>>>,
}

impl CliCatalog {
    fn new(a: &CatalogArgs) -> Result<Self> {
        let names = asset::list_assets(&a.cache_dir).ok().map(|v| v.into_iter().collect::<HashSet<_>>());
        if names.is_none() {
            eprintln!("note: no assets found in {}; asset names are not checked", a.cache_dir.display());
        }
        let real = match &a.engine {
            Some(e) => {
                let m = pipeline::Meta::load(e).with_context(|| format!("reading the meta of {}", e.display()))?;
                Some((a.cache_dir.clone(), a.data_root.clone(), a.calib_dir.clone(), m.src_res(), m.fov_rad))
            }
            None => None,
        };
        Ok(Self { names, real, cache: RefCell::new(HashMap::new()) })
    }

    fn real_extents(&self) -> bool {
        self.real.is_some()
    }
}

impl AssetCatalog for CliCatalog {
    fn exists(&self, name: &str) -> bool {
        self.names.as_ref().map_or(true, |s| s.contains(name))
    }

    fn bounds(&self, name: &str) -> Option<Bounds> {
        if !self.exists(name) {
            return None;
        }
        let Some((cache, data, calib, res, fov)) = &self.real else { return DefaultCatalog.bounds(name) };
        if let Some(b) = self.cache.borrow().get(name) {
            return *b;
        }
        let b = match asset::load_asset(name, cache, data, calib, *res, *fov) {
            Ok(a) => Some(a.bounds),
            Err(e) => {
                eprintln!("warning: asset \"{name}\" could not be loaded for its extent: {e:#}");
                None
            }
        };
        self.cache.borrow_mut().insert(name.to_string(), b);
        b
    }
}

fn validate(a: ValidateArgs) -> Result<()> {
    let cat = CliCatalog::new(&a.catalog)?;
    let l = loader(a.lenient);
    let text = read(&a.file)?;
    let mut warnings = tools::validate(&l, text.clone(), Some(a.file.clone()), &cat)?;
    warnings.extend(check_scripts(&l, text, &a.file)?);
    for w in &warnings {
        eprintln!("warning: {w}");
    }
    if a.deny_warnings && !warnings.is_empty() {
        bail!("{}: {} warning(s)", a.file.display(), warnings.len());
    }
    println!("{}: ok{}", a.file.display(), if warnings.is_empty() { String::new() } else { format!(" ({} warning(s))", warnings.len()) });
    Ok(())
}

/// Builds the parameters of every `Script` node without running anything (doc 04 section 6): those of the scene's entities and of
/// the prefabs its scatter generators use. Bad parameters are an error. A name this program does not know is only a warning,
/// because a game crate may register its own scripts. (Here and not in `unr-scene`, which must not depend on `unr-script`.)
fn check_scripts(l: &SceneLoader, text: String, path: &Path) -> Result<Vec<String>> {
    let reg = ScriptRegistry::with_builtins();
    let loaded = l.load_str(text, Some(path.to_path_buf()))?;
    let mut found: Vec<_> = loaded.world.query::<Scripts>().flat_map(|(_, s)| s.0.clone()).collect();
    if let Some(b) = &loaded.binding {
        for p in b.doc.generators.iter().flat_map(|g| &g.prefabs) {
            if let Ok(r) = b.doc.resolve_prefab(p) {
                found.extend(r.scripts);
            }
        }
    }
    let mut warnings = Vec::new();
    for s in found {
        if !reg.contains(&s.name) {
            warnings.push(format!("Script \"{}\" is not a built-in script, so its parameters were not checked", s.name));
        } else {
            reg.validate(&s.name, &s.params).map_err(|e| anyhow!("{}: {e}", path.display()))?;
        }
    }
    warnings.sort();
    warnings.dedup();
    Ok(warnings)
}

fn fmt(a: FmtArgs) -> Result<()> {
    let text = read(&a.file)?;
    let out = tools::format_text(&text).map_err(|e| anyhow!("{}: {e}", a.file.display()))?;
    let same = out == text;
    if a.check {
        if !same {
            bail!("{} is not formatted (run `scene fmt {0}`)", a.file.display());
        }
        println!("{}: formatted", a.file.display());
    } else if a.stdout {
        print!("{out}");
    } else if same {
        println!("{}: already formatted", a.file.display());
    } else {
        std::fs::write(&a.file, out).with_context(|| format!("writing {}", a.file.display()))?;
        println!("{}: formatted", a.file.display());
    }
    Ok(())
}

fn diff(a: DiffArgs) -> Result<()> {
    let l = SceneLoader::new();
    let (da, db) = (unr_scene::parse::parse_file(&a.a)?, unr_scene::parse::parse_file(&a.b)?);
    let lines = tools::diff(&da, &db, &l.registry)?;
    if lines.is_empty() {
        println!("no differences");
        return Ok(());
    }
    for line in &lines {
        println!("{line}");
    }
    if a.exit_code {
        bail!("{} difference(s)", lines.len());
    }
    Ok(())
}

fn bake(a: BakeArgs) -> Result<()> {
    let cat = CliCatalog::new(&a.catalog)?;
    if !cat.real_extents() {
        eprintln!("note: no --engine given, so positions assume a default asset extent; the app would place the objects differently");
    }
    let text = read(&a.file)?;
    let baked = tools::bake(&loader(a.lenient), text.clone(), Some(a.file.clone()), &cat)?;
    if baked == text && a.out.is_none() {
        println!("{}: no scatter generators, nothing to bake", a.file.display());
        return Ok(());
    }
    let target = a.out.as_deref().unwrap_or(&a.file);
    std::fs::write(target, baked).with_context(|| format!("writing {}", target.display()))?;
    println!("{}: baked", target.display());
    Ok(())
}

fn import_json(a: ImportArgs) -> Result<()> {
    let out = a.out.clone().unwrap_or_else(|| a.json.with_extension(unr_scene::EXTENSION));
    if out.exists() && !a.force {
        bail!("{} already exists (use --force to overwrite)", out.display());
    }
    let name = a.name.clone().unwrap_or_else(|| out.file_stem().map_or_else(|| "scene".to_string(), |s| s.to_string_lossy().into_owned()));
    let l = SceneLoader::new();
    let doc = unr_scene::import_json::import_json(&read(&a.json)?, &l.registry, &name).map_err(|e| anyhow!("{}: {e}", a.json.display()))?;
    let text = doc.to_text().map_err(|e| anyhow!(e))?;
    // what is written must load again
    let loaded = l.load_str(text.clone(), Some(out.clone()))?;
    std::fs::write(&out, &text).with_context(|| format!("writing {}", out.display()))?;
    println!("{} -> {}: {} object(s), {} light block(s)", a.json.display(), out.display(), loaded.world.query::<NeuralSprite>().count(), loaded.world.query::<Light>().count());
    Ok(())
}
