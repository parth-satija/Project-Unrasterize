//! One dark editor theme: neutral greys, a single blue accent, compact and consistent spacing.
use eframe::egui::{self, Color32, CornerRadius, FontFamily, FontId, Stroke, TextStyle};

pub(super) fn apply(ctx: &egui::Context) {
    let grey = Color32::from_gray;
    let accent = Color32::from_rgb(58, 114, 196);
    ctx.set_theme(egui::Theme::Dark);
    ctx.all_styles_mut(|s| {
        let v = &mut s.visuals;
        v.panel_fill = grey(37);
        v.window_fill = grey(42);
        v.extreme_bg_color = grey(24); // text fields, scroll tracks
        v.faint_bg_color = grey(44);
        v.window_stroke = Stroke::new(1.0, grey(62));
        v.selection.bg_fill = accent;
        v.selection.stroke = Stroke::new(1.0, Color32::WHITE);
        v.hyperlink_color = accent;
        v.window_corner_radius = CornerRadius::same(6);
        v.menu_corner_radius = CornerRadius::same(4);

        let w = &mut v.widgets;
        w.noninteractive.bg_stroke = Stroke::new(1.0, grey(24)); // panel dividers
        w.noninteractive.fg_stroke = Stroke::new(1.0, grey(196));
        for (state, fill, text) in [(&mut w.inactive, 58, 212), (&mut w.hovered, 74, 240), (&mut w.active, 88, 255), (&mut w.open, 50, 230)] {
            state.bg_fill = grey(fill);
            state.weak_bg_fill = grey(fill);
            state.fg_stroke = Stroke::new(1.0, grey(text));
            state.bg_stroke = Stroke::NONE;
            state.corner_radius = CornerRadius::same(3);
            state.expansion = 0.0;
        }
        w.hovered.bg_stroke = Stroke::new(1.0, grey(105));

        s.spacing.item_spacing = egui::vec2(6.0, 5.0);
        s.spacing.button_padding = egui::vec2(8.0, 3.0);
        s.spacing.interact_size.y = 22.0;
        s.spacing.indent = 14.0;
        s.spacing.slider_width = 130.0;

        for (style, size, family) in [
            (TextStyle::Heading, 18.0, FontFamily::Proportional),
            (TextStyle::Body, 13.0, FontFamily::Proportional),
            (TextStyle::Button, 13.0, FontFamily::Proportional),
            (TextStyle::Small, 10.5, FontFamily::Proportional),
            (TextStyle::Monospace, 11.5, FontFamily::Monospace),
        ] {
            s.text_styles.insert(style, FontId::new(size, family));
        }
    });
}
