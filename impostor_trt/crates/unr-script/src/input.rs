//! Input (phase 4c): a backend-agnostic snapshot of keys, mouse buttons, mouse motion and wheel, read by scripts through named
//! actions (`axis("move_forward")`, `just_pressed("jump")`) that a rebindable `input.kdl` maps to keys.
//!
//! Decision (doc 04, open question 1): written here, not borrowed. `viewer.rs` reacts to discrete winit key events, `gui.rs` polls
//! egui (`key_down`, raw `MouseMoved`); a crate built around one of the two would not fit the other, and what scripts need is small.
//! Each backend just tells `Input` what is down (`set_down`, every frame or on change) and how far the mouse moved; `Input` works
//! out "just pressed" itself. The app decides what to feed: when the cursor is not captured or a text field has focus it feeds
//! nothing, so scripts never need to know about UI focus.
use std::collections::{HashMap, HashSet};

macro_rules! keys {
    ($($v:ident),* $(,)?) => {
        /// A key or mouse button.
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        pub enum Key {
            $(
                #[doc = concat!("The `", stringify!($v), "` key or button.")]
                $v
            ),*
        }

        impl Key {
            /// Every key.
            pub const ALL: &'static [Key] = &[$(Key::$v),*];

            /// The name used in `input.kdl`.
            pub fn name(self) -> &'static str {
                match self { $(Key::$v => stringify!($v)),* }
            }

            /// The key called `s` in `input.kdl`.
            pub fn from_name(s: &str) -> Option<Key> {
                $(if s == stringify!($v) { return Some(Key::$v); })*
                None
            }
        }
    };
}

keys!(W, A, S, D, I, J, K, L, C, V, Q, E, R, F, G, X, Space, Shift, Delete, Escape, F5, F9, Num1, Num2, Num3, Num4, Num5, Num6, Num7, Num8, Num9, MouseLeft, MouseRight, MouseMiddle);

/// What a named action reads.
#[derive(Clone, Debug, PartialEq)]
pub enum Binding {
    /// down while any of the keys is down
    Button(Vec<Key>),
    /// +1 for each positive key down, -1 for each negative one
    Axis {
        /// keys that push the value up
        positive: Vec<Key>,
        /// keys that push it down
        negative: Vec<Key>,
    },
}

/// Action name -> binding.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct InputMap {
    bindings: HashMap<String, Binding>,
}

impl InputMap {
    /// The bindings of the old built-in scene controls (WASD, Shift, Space, mouse buttons, 1-9, Q / E, R / F, G, X / Delete).
    pub fn defaults() -> Self {
        let mut m = InputMap::default();
        m.axis("move_forward", &[Key::W], &[Key::S]);
        m.axis("move_right", &[Key::D], &[Key::A]);
        m.axis("ijkl_forward", &[Key::I], &[Key::K]);
        m.axis("ijkl_right", &[Key::L], &[Key::J]);
        m.button("sprint", &[Key::Shift]);
        m.button("jump", &[Key::Space]);
        m.button("fly_toggle", &[Key::V]);
        m.axis("fly_vertical", &[Key::Space], &[Key::C]);
        m.button("place", &[Key::MouseLeft]);
        m.button("remove", &[Key::MouseRight, Key::X, Key::Delete]);
        m.button("rotate_left", &[Key::Q]);
        m.button("rotate_right", &[Key::E]);
        m.button("scale_up", &[Key::R]);
        m.button("scale_down", &[Key::F]);
        m.button("snap", &[Key::G]);
        for (i, k) in [Key::Num1, Key::Num2, Key::Num3, Key::Num4, Key::Num5, Key::Num6, Key::Num7, Key::Num8, Key::Num9].iter().enumerate() {
            m.button(&format!("slot_{}", i + 1), &[*k]);
        }
        m
    }

    /// Binds a button action.
    pub fn button(&mut self, name: &str, keys: &[Key]) {
        self.bindings.insert(name.to_string(), Binding::Button(keys.to_vec()));
    }

    /// Binds an axis action.
    pub fn axis(&mut self, name: &str, positive: &[Key], negative: &[Key]) {
        self.bindings.insert(name.to_string(), Binding::Axis { positive: positive.to_vec(), negative: negative.to_vec() });
    }

    /// Reads an `input.kdl`:
    ///
    /// ```kdl
    /// input {
    ///   axis "move_forward" positive="W" negative="S"
    ///   button "remove" "MouseRight" "X" "Delete"
    /// }
    /// ```
    ///
    /// Starts from the defaults, so a file only lists what it changes.
    pub fn from_kdl(text: &str) -> Result<Self, String> {
        let doc = kdl::KdlDocument::parse(text).map_err(|e| format!("input.kdl does not parse: {e}"))?;
        let node = doc.nodes().iter().find(|n| n.name().value() == "input").ok_or("input.kdl has no `input` node")?;
        let mut m = InputMap::defaults();
        let key = |s: &str| Key::from_name(s).ok_or_else(|| format!("input.kdl: unknown key \"{s}\" (known: {})", Key::ALL.iter().map(|k| k.name()).collect::<Vec<_>>().join(", ")));
        for n in node.children().map(|c| c.nodes()).unwrap_or(&[]) {
            let positional: Vec<&str> = n.entries().iter().filter(|e| e.name().is_none()).filter_map(|e| e.value().as_string()).collect();
            let prop = |k: &str| -> Vec<&str> { n.entries().iter().filter(|e| e.name().map_or(false, |x| x.value() == k)).filter_map(|e| e.value().as_string()).collect() };
            let action = *positional.first().ok_or_else(|| format!("input.kdl: `{}` needs an action name", n.name().value()))?;
            match n.name().value() {
                "button" => {
                    let ks = positional[1..].iter().map(|s| key(s)).collect::<Result<Vec<_>, _>>()?;
                    m.bindings.insert(action.to_string(), Binding::Button(ks));
                }
                "axis" => {
                    let pos = prop("positive").iter().map(|s| key(s)).collect::<Result<Vec<_>, _>>()?;
                    let neg = prop("negative").iter().map(|s| key(s)).collect::<Result<Vec<_>, _>>()?;
                    m.bindings.insert(action.to_string(), Binding::Axis { positive: pos, negative: neg });
                }
                other => return Err(format!("input.kdl: unknown node `{other}` (use `button` or `axis`)")),
            }
        }
        Ok(m)
    }
}

/// The input state scripts read.
#[derive(Clone, Debug)]
pub struct Input {
    map: InputMap,
    down: HashSet<Key>,
    just: HashSet<Key>,
    mouse: (f64, f64),
    wheel: f64,
}

impl Default for Input {
    fn default() -> Self {
        Self::new(InputMap::defaults())
    }
}

impl Input {
    /// Input with these bindings.
    pub fn new(map: InputMap) -> Self {
        Self { map, down: HashSet::new(), just: HashSet::new(), mouse: (0.0, 0.0), wheel: 0.0 }
    }

    /// Replaces the bindings (a reloaded `input.kdl`).
    pub fn set_map(&mut self, map: InputMap) {
        self.map = map;
    }

    // ---- fed by the backend --------------------------------------------------------------------------------------------------

    /// A key or button is down (`true`) or up. Calling it every frame with the current state is fine: only a change from up to down
    /// counts as "just pressed".
    pub fn set_down(&mut self, k: Key, down: bool) {
        if down {
            if self.down.insert(k) {
                self.just.insert(k);
            }
        } else {
            self.down.remove(&k);
        }
    }

    /// The mouse moved by this many pixels (device motion, not cursor position).
    pub fn mouse_motion(&mut self, dx: f64, dy: f64) {
        self.mouse.0 += dx;
        self.mouse.1 += dy;
    }

    /// The wheel turned (positive = scrolled up).
    pub fn scroll(&mut self, dy: f64) {
        self.wheel += dy;
    }

    /// Releases everything (the window lost focus).
    pub fn release_all(&mut self) {
        self.down.clear();
    }

    /// Ends the frame: "just pressed", mouse motion and wheel start again from zero. The engine calls this after every tick.
    pub fn end_frame(&mut self) {
        self.just.clear();
        self.mouse = (0.0, 0.0);
        self.wheel = 0.0;
    }

    // ---- read by scripts -----------------------------------------------------------------------------------------------------

    /// Is the action held? (Unknown action: false.)
    pub fn pressed(&self, action: &str) -> bool {
        self.any(action, &self.down)
    }

    /// Did the action go down this frame?
    pub fn just_pressed(&self, action: &str) -> bool {
        self.any(action, &self.just)
    }

    /// The value of an axis action in -1..=1 (a button action gives 0 or 1).
    pub fn axis(&self, action: &str) -> f64 {
        match self.map.bindings.get(action) {
            Some(Binding::Axis { positive, negative }) => positive.iter().any(|k| self.down.contains(k)) as i32 as f64 - negative.iter().any(|k| self.down.contains(k)) as i32 as f64,
            Some(Binding::Button(ks)) => ks.iter().any(|k| self.down.contains(k)) as i32 as f64,
            None => 0.0,
        }
    }

    /// Mouse motion this frame in pixels.
    pub fn mouse_delta(&self) -> (f64, f64) {
        self.mouse
    }

    /// Wheel motion this frame.
    pub fn wheel(&self) -> f64 {
        self.wheel
    }

    fn any(&self, action: &str, set: &HashSet<Key>) -> bool {
        match self.map.bindings.get(action) {
            Some(Binding::Button(ks)) => ks.iter().any(|k| set.contains(k)),
            Some(Binding::Axis { positive, negative }) => positive.iter().chain(negative).any(|k| set.contains(k)),
            None => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn axes_buttons_and_just_pressed() {
        let mut i = Input::default();
        i.set_down(Key::W, true);
        i.set_down(Key::A, true);
        assert_eq!((i.axis("move_forward"), i.axis("move_right")), (1.0, -1.0));
        assert!(i.just_pressed("move_forward") && i.pressed("move_forward"));
        i.end_frame();
        i.set_down(Key::W, true); // polled again while held: not a new press
        assert!(!i.just_pressed("move_forward") && i.pressed("move_forward"));
        i.set_down(Key::W, false);
        i.set_down(Key::S, true);
        assert_eq!(i.axis("move_forward"), -1.0);
        assert!(!i.pressed("nonsense") && i.axis("nonsense") == 0.0);
    }

    #[test]
    fn mouse_motion_adds_up_and_clears_at_frame_end() {
        let mut i = Input::default();
        i.mouse_motion(3.0, -1.0);
        i.mouse_motion(2.0, 0.5);
        i.scroll(1.0);
        assert_eq!((i.mouse_delta(), i.wheel()), ((5.0, -0.5), 1.0));
        i.end_frame();
        assert_eq!((i.mouse_delta(), i.wheel()), ((0.0, 0.0), 0.0));
    }

    #[test]
    fn input_kdl_changes_only_what_it_lists() {
        let m = InputMap::from_kdl("input {\n  button \"jump\" \"Q\"\n  axis \"move_forward\" positive=\"Num1\" negative=\"Num2\"\n}\n").unwrap();
        let mut i = Input::new(m);
        i.set_down(Key::Q, true);
        i.set_down(Key::D, true);
        assert!(i.pressed("jump") && i.axis("move_right") == 1.0, "unlisted actions keep their default");
        assert!(InputMap::from_kdl("input { button \"x\" \"Nope\" }").unwrap_err().contains("unknown key"));
    }
}
