---
title: "Deferred: colour without a colour network"
description: Ideas for filling region colour by lookup or diffusion instead of a colour-predicting network.
---

# Deferred ideas: colour without a colour-predicting network

> [!CAUTION]
> **Ideas only: not started, not measured, no commitment.** Revisit only after [`fu7functest`](04-pilot-fu7functest.md) passes its gates. All sizes and times are estimates from stated assumptions.

The curves sharpen edges ([using the curves](03-model-and-sharpening.md#using-the-curves)) but do not supply the colour inside a region. The question collected here is whether the network can be relieved of filling in colour, so that it predicts a **pointer** (which region, which surface position, which source) and the colour is fetched from something seen or baked.

## Constraints common to every route

- **Registration.** The depth error of Model 1 (about 3 to 4 px at 1024 px, see [risks](05-risks-and-order-of-work.md#risks-and-open-questions)) turns a pointer into sharp colour in the wrong place. Smooth and stochastic regions tolerate that; text and logos do not.
- **Unseen surface.** Every lookup route needs a deterministic filler for pixels that no source or atlas covers (diffusion from neighbouring colours, region mean, symmetry, a procedural fill). The filler gives plausible colour, not recovered colour.
- **Lighting.** Store albedo and add shading from the normals; lit renders bake lighting into the stored colour. View-dependent effects such as highlights need a material model.
- **Guardrail.** Where a network is kept, restrict it to flagged regions (holes, unseen areas), clamp the size of its correction and report where it was used.

## UV lookup (sections of the unwrapped texture)

Idea: break the object into the sections of its UV texture, predict per region which section it is, and apply that section's texture by vector maths.

- **Depth alone cannot give UV.** UV is authored data (seams, packing, rotation, mirroring), not a function of the shape. Closed forms exist only for simple shapes (a cube face by homography, a cylinder by angle and height); an arbitrary mesh has none.
- **It can be carried through the warp instead.** Export per-pixel UV and chart ID for each source view, warp them into the target with the depth as Model 1 does for colour, upsample them with the curves as barriers (UV is smooth inside a region and jumps exactly at a curve), and sample the atlas at full resolution. Colour is then looked up, not generated.
- **Chart borders are not the visible lines.** A seam is often invisible (the wrap-around line of a cylinder), so contours and creases do not enclose charts. Predict a dense chart label per pixel and let the curves sharpen its borders; a flood fill of closed loops leaks through any gap. Chart numbers are arbitrary per asset, so labels must be propagated from the sources, not classified.
- **Costs.** The atlas is per-asset data at runtime (a 4096² texture is tens of MB, estimate); assets without usable UVs (overlapping or mirrored islands, none) must be filtered out, like the [alignment gate](02-curve-sets-and-data.md#ground-truth-and-data). Interpolating UV across seams or between charts gives garbage, so interpolation stops at chart changes.
- **Variant:** use all 118 views as a UV-tagged point cloud for wider coverage. It is mesh-like and changes the "no mesh" positioning (as variant B of the pilot does).

## UVW (position-keyed lookup)

glTF stores only 2D UV, so any W would be built at bake time. Three readings:

| Reading | Verdict |
|---|---|
| W as a chart or layer label | adds no information |
| W as **object-space position**, a solid texture that needs no unwrap and has no seams | the useful one |
| W as triplanar projection | re-textures the object, so it does not recover the original |

The useful one is position-keyed colour stored in a sparse surface grid, a hash grid or coloured points. Depth error carries through unchanged, thin structures leak colour between nearby surfaces (separate them with normals or a surface ID), and material borders still need the curves as barriers.

## Colour curves (diffusion curves)

Extend each curve with the albedo on its left and right side; the interior colour is the smooth solution of a diffusion between the curves, so it is resolution-independent. The screen-space version (project the source curves with their colours into the target camera and solve there) needs no UV and is the one to try first.

| Suits | Weaknesses |
|---|---|
| flat and gradient regions, decals, logos and text; tolerates small misregistration in smooth regions | dense textures (grain, fabric, scans) need so many curves that the compression argument disappears; texture edges, unlike geometric ones, are not in the mesh, so vectorising the albedo is an ill-posed fit; fine detail between curves needs a residual |

## Exponential level of detail with procedural or exemplar fills

Edge length grows roughly linearly with resolution while detail inside regions grows with area (reasoning, not measured), so an exponential level-of-detail scheme can keep adding curves for structure while a synthesised fill covers the area detail. Three kinds of region:

1. flat or gradient regions: colour curves;
2. stationary or oriented stochastic regions (wood, stone, fabric): a procedural fill, or an exemplar tile synthesised at any resolution, with the orientation taken from the curves;
3. unique detail (text, logos, painted marks): finer curve levels or a raster residual.

A fill keyed to stable object-space coordinates does not care about the registration error that spoils sharp lookups.

**Hard parts:** fitting procedural parameters to an arbitrary region is an inverse problem (hence exemplars); synthesised regions match statistics, not pixels (judge by LPIPS and texture statistics, not PSNR); crawling if the coordinates come from noisy per-frame depth; a classifier is needed to tell the region kinds apart; and it competes with M5's detail transfer.

## Long-term vision: a line layer plus a fill pass

A renderer in two layers:

1. a line layer (the curve set, with visibility resolved among the lines, which is cheap next to per-pixel work);
2. a fill pass (colour curves, procedural fills, raster residual) at lower resolution and upsampled with the lines as barriers;
3. shading from normals and depth.

**Difficulties:**

- smooth surfaces have no lines, so large regions need shading from normals;
- closed regions are fragile (predict region labels densely);
- shadows, reflections and transparency do not come from lines;
- dense creases collapse below a pixel at distance and flicker, so the level of detail must drop minor lines early;
- a scene needs a streamable set of world curves;
- animated or skinned assets change their creases per frame;
- interiors make line visibility the dominant cost.

This is a long-term target, not a planned deliverable.

## Other routes that move colour out of the network

| Route | What the model still predicts | What stores the colour | Main risk |
|---|---|---|---|
| Pure source copy (Model 1's warp, taken to the limit) | blend weights or a source index only | the K source images | disoccluded areas have nothing to copy |
| View-dependent texturing (best views blended by angle) | little or nothing | all 118 views or a subset | storage per asset, seams between views |
| Coloured surface points or splats | little | per-asset coloured points | mesh-like; needs per-asset fitting |
| Palette indices | region and palette index | a small palette per asset | only suits stylised assets |
| Material library | material class per region | a shared library plus parameters | misclassified regions look wrong |
| Exemplar tiles | region and orientation | one tile per region | plausible, not faithful |
| Symmetry or tiling reuse | the symmetry or repeat | half the data or one repeat | only assets that have it |
| Constrained residual | a small bounded correction | the transfer's own source | guarantees less than the others |

The cheapest first baseline is the existing warp with more of the 118 views, picked by viewing angle. Its coverage (how much of the target it reproduces exactly) is a better guide for choosing among the other routes than any of them is alone.

## Next

[A swarm of tiny models, and cheap tests](07-deferred-swarm-and-tests.md).
