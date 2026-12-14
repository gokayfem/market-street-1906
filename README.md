# A Trip Down Market Street Before the Fire

**[Run the restoration in WebGL 2](https://gokayfem.github.io/market-street-1906/glsl.html)** · [Watch the rendered comparison](https://gokayfem.github.io/market-street-1906/) · [Direct comparison MP4](https://v3b.fal.media/files/b/0ab66663/f8jNPSe6LeKv6KDQ7dqEX_Market-Street-1906.mp4)

San Francisco, April 14, 1906. The camera rides a cable car to the Ferry Building and turns to face the city four days before the earthquake. By the Miles Brothers. Camera by Harry Miles. **35 mm source scan courtesy of [Prelinger Archives](https://archive.org/details/MarketStreet19064KScan20181016).** The [Library of Congress](https://www.loc.gov/item/00694408/) catalogs the film and [David Kiehn describes how he dated it](https://www.loc.gov/static/programs/national-film-preservation-board/documents/Trip_Down_Market_Street_kiehn.pdf).

The live player takes the monochrome scan as input. The GPU estimates movement, restores each exposure and applies a historically informed color interpretation. The print cannot establish the exact colors. The original scene, including the splice visible near the end, remains in the frame.

## Watch and inspect

Select **Side by side** or drag the divider in **Wipe**. Compare against either the scan or the restored monochrome picture. The two sides share an exposure index. The scan includes camera weave, so outlines can move across the divider. **Scan**, **Mono** and **Color** each fill the viewer.

| Control | Action |
| --- | --- |
| Space | Play or pause |
| Left and right | Move one exposure |
| Shift with left or right | Move one second |
| 1 through 5 | Switch views |
| F | Full screen |

The target speed is 16 exposures per second. Playback slows when the GPU, decoder or connection falls behind. For screening at a fixed speed, use the rendered version. The default live view renders 720 × 540 per side. Select 1440 × 1080 for closer inspection on a capable GPU. These web settings use different motion grids, image scales and source precision from the high-resolution Metal render. Differences in fine grain, repairs, registration and color boundaries are expected.

## Run locally

Save [glsl.html](https://gokayfem.github.io/market-street-1906/glsl.html) and open it in a modern browser. No build, account or API key is required. The HTML includes the complete shader, palette, track data and AVC packet index. The browser needs WebGL 2, renderable half-float textures and H.264 decoding. WebCodecs supports indexed access. A media element can seek one exposure at a time on browsers without WebCodecs.

Playback streams a [590 MB monochrome input file](https://v3b.fal.media/files/b/0ab66706/gnlwGHvRbgFYm6Ky-QHIk_Market-Street-Scan.mp4) in one-second groups. For offline use, save the MP4 as well, expand **How it runs** and choose the local scan. The index is specific to that exact file.

Input SHA-256 is `eb1e240649b98917298b2e78e9f0389bc8615c4273a4842137c5c06c77c5a48e`.

## Shader and host

[Market-Street-1906.glsl](Market-Street-1906.glsl) is a single GLSL ES 3.00 fragment source with 26 passes. Select one by defining `PASS` immediately after the version line. The default pass presents the result. The same source is embedded in [glsl.html](glsl.html) inside the script element with ID `glsl`. To change the shader in the viewer, edit that block. The host compiles a variant for each pass and binds the input textures in declaration order. It also supplies a full-screen triangle, allocates the framebuffer pool, schedules passes, feeds decoded exposures to WebGL and handles playback. No server-side rendering is involved.

| Passes | Work |
| --- | --- |
| 1–4 | Import the decoded picture, pad the registered aperture for color, build luma pyramids and match patches from coarse to fine. |
| 5–9 | Fit camera movement and density changes, smooth the path across up to nine neighbors in each direction, identify vertical marks and check motion by matching in reverse. |
| 10–17 | Test outliers against four neighbors and local structure, mend selected tears, reduce noise, shape print contrast and register with a six-tap-per-axis Lanczos kernel. |
| 18–22 | Interpolate 225 material and perspective tracks from 1,729 keyed positions, estimate sky coverage, apply material colors and refine with local luminance. |
| 23–26 | Estimate residual flicker, check moving color against adjacent pictures, develop the final image and present the selected view. |

Intermediate targets use R16F and RGBA16F. Key data uses RGBA32F. The host keeps a sliding window of exposures and reuses released textures. The image origin stays at the upper left until presentation. Motion vectors use the 3328 × 2560 scan aperture or the 1536 × 1152 padded color grid as reference units. The host keeps the AVC timestamps, track indices and repair gates separate from image analysis. There is no neural inference, synthetic motion or image readback in the player.

The [Metal source](Market-Street-1906.metal) and [rendered player](index.html) remain available for comparison.

## Source and interpretation

The source is the 4096 × 3072 full-width ProRes export `Market_Street_1906_4K_scan_20181016.mov`. This continuous excerpt runs from 08:00.000 to 11:44.500, end exclusive. Source packets 11520 through 16907 contain 1,796 groups of A A B. Keeping A and B once each gives 3,592 pictures and 224.5 seconds. The 16 fps cadence follows the transfer. Actual hand-crank speed is uncertain.

For web delivery a preparatory GPU shader selected those exposures and averaged 2 × 2 samples of the monochrome scan aperture starting at (464, 368), retaining registration margins. The result was packed as limited-range 1664 × 1280 AVC with neutral chroma, 16-frame key intervals and no B frames. The browser decodes to a video texture before the GLSL passes run. This compressed input contains no stabilization, cleanup, grading or color.

The [SFMTA history of route colors](https://www.sfmta.com/blog/lost-rainbow-cable-cars-market-street) informed Haight red and Hayes green. The [Historic American Buildings Survey](https://tile.loc.gov/storage-services/master/pnp/habshaer/ca/ca0600/ca0641/data/ca0641data.pdf) describes the Ferry Building's sandstone. [Period tailoring at the Metropolitan Museum](https://www.metmuseum.org/art/collection/search/157423) informed the clothing. Individual garments, skin tones, vehicles, signs, sky and reflections are artistic judgments. Some dust, motion blur, scratches, color spill and visible joins remain, especially in crowded or strongly backlit scenes.
