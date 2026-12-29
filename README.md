# Painted PT · Natural light

[**Download the interactive gallery**](https://github.com/jlrouzies-fr/PokeV-Recomp/archive/refs/heads/painted-pt-gallery.zip) · [Eight FLUX targets](targets/) · [Replay data](scenes.json) · [Renderer handoff](https://github.com/jlrouzies-fr/PokeV-Recomp/blob/32211b5669d6ad6b53b8d4f041d6fdcd52737faf/docs/SCARLET-PAINTED-HANDOFF.md)

**Natural light** is the approved direction. The middle column shows FLUX.2 Klein concepts. The outer columns show separate game captures. Click any image for a larger view.

Extract the ZIP and open **index.html** in a browser to zoom, switch builds and inspect matching frames. Start with **Badlands**, then **Fuecoco**. The gallery runs offline. The **Previous FLUX** images and slider variants show earlier experiments.

## Game comparisons

Keep the direction, contrast and color of the traced light. Use fine contours and smooth transitions to describe shape. Preserve deep shadows and white eye highlights without lifting exposure across the character.

### Badlands

Read the cliff above the crates. The old cracks were heavy and the new planes lost too much structure. Aim for angular changes at medium scale, a few tapered creases, warm lit rock and neutral shade.

| Vanilla | FLUX target · Natural light | Painted PT · 1920 × 1080 |
|:---:|:---:|:---:|
| [![Badlands vanilla](captures/desert-vanilla.webp)](captures/desert-vanilla.webp) | [![Badlands target](targets/desert.png)](targets/desert.png) | [![Badlands Painted PT](captures/desert-painted.webp)](captures/desert-painted.webp) |

Base textures · limited memory, history off · frame 1760 · gameplay · [Previous build](captures/desert-previous.webp) · Same frame [PT input](same-frame/desert-pt.png) / [painted output](same-frame/desert-painted.png)

### Fuecoco

Keep both white catchlights, a fine profile around the yellow crest and a soft transition across the snout. The camera and pose vary between captures.

| Vanilla | FLUX target · Natural light | Painted PT · 1920 × 1080 |
|:---:|:---:|:---:|
| [![Fuecoco vanilla](captures/fire-vanilla.webp)](captures/fire-vanilla.webp) | [![Fuecoco target](targets/fire.png)](targets/fire.png) | [![Fuecoco Painted PT](captures/fire-painted.webp)](captures/fire-painted.webp) |

Four HD path maps · limited memory, history off · frame 1270 · photo mode · [Previous build](captures/fire-previous.webp)

### Sprigatito & Quaxly

Preserve the two silhouettes and small feet on the paving. Check the leaf tips, eyes and feather crest at gameplay scale.

| Vanilla | FLUX target · Natural light | Painted PT · 1920 × 1080 |
|:---:|:---:|:---:|
| [![Sprigatito & Quaxly vanilla](captures/pair-vanilla.webp)](captures/pair-vanilla.webp) | [![Sprigatito & Quaxly target](targets/pair.png)](targets/pair.png) | [![Sprigatito & Quaxly Painted PT](captures/pair-painted.webp)](captures/pair-painted.webp) |

Four HD path maps · limited memory, history off · frame 1129 · photo mode · [Previous build](captures/pair-previous.webp)

### Starters

Check the stone height around Quaxly’s feet. The latest view uses four HD path maps at 12 mm. The previous build used the full pack at 70 mm.

| Vanilla | FLUX target · Natural light | Painted PT · 3840 × 2160 |
|:---:|:---:|:---:|
| [![Starters vanilla](captures/garden-vanilla.webp)](captures/garden-vanilla.webp) | [![Starters target](targets/garden.png)](targets/garden.png) | [![Starters Painted PT](captures/garden-painted.webp)](captures/garden-painted.webp) |

Four HD path maps · frame 1060 · gameplay · [Previous build](captures/garden-previous.webp) · Same frame [PT input](same-frame/garden-pt.png) / [painted output](same-frame/garden-painted.png)

### Field

Compare the trainer’s hat, sleeves and legs in shadow. Limit outlines to actors and solid forms. Watch for black lines around pale grass and leaves.

| Vanilla | FLUX target · Natural light | Painted PT · 3840 × 2160 |
|:---:|:---:|:---:|
| [![Field vanilla](captures/field-vanilla.webp)](captures/field-vanilla.webp) | [![Field target](targets/field.png)](targets/field.png) | [![Field Painted PT](captures/field-painted.webp)](captures/field-painted.webp) |

Base textures · frame 985 · gameplay · [Previous build](captures/field-previous.webp) · Same frame [PT input](same-frame/field-pt.png) / [painted output](same-frame/field-painted.png)

### Waterfall

Keep the waterfall luminous with visible detail and distinct planes in the surrounding cliffs. Recheck the shoreline in motion.

| Vanilla | FLUX target · Natural light | Painted PT · 3840 × 2160 |
|:---:|:---:|:---:|
| [![Waterfall vanilla](captures/coast-vanilla.webp)](captures/coast-vanilla.webp) | [![Waterfall target](targets/coast.png)](targets/coast.png) | [![Waterfall Painted PT](captures/coast-painted.webp)](captures/coast-painted.webp) |

Base textures · frame 1840 · gameplay · [Previous build](captures/coast-previous.webp) · Same frame [PT input](same-frame/coast-pt.png) / [painted output](same-frame/coast-painted.png)

## Art studies

These two views pair the supplied screenshots with generated concepts. They have no matching in-game Painted PT capture. The slider in **PaintedLight.html** opens on Natural light.

| Supplied reference | FLUX target · Natural light |
|:---:|:---:|
| [![Pokémon reference](studies/friends-ref.png)](studies/friends-ref.png) | [![Pokémon target](targets/friends.png)](targets/friends.png) |
| [![Overlook reference](studies/falls-ref.png)](studies/falls-ref.png) | [![Overlook target](targets/falls.png)](targets/falls.png) |

## Reproducing the comparisons

This snapshot accompanies [the integrated renderer](https://github.com/jlrouzies-fr/PokeV-Recomp/blob/32211b5669d6ad6b53b8d4f041d6fdcd52737faf/docs/SCARLET-PAINTED-HANDOFF.md) at `32211b5`. The branch **painted-pt-gallery** contains visual references only. Keep it separate from the renderer checkout.

- [scenes.json](scenes.json) records the approved target, camera inputs, save label, clock and captured frame for each available replay. Save labels refer to local test copies. No saves or texture packs are included.
- [targets](targets/) contains the original PNGs. The two close-ups extend the approved art direction to individual starters. Treat the game's markings, anatomy and UI as authoritative.
- [captures](captures/) contains full-dimension WebP previews. Pose, weather, texture coverage and resolution can change between runs. The earlier standalone PT preview is a nearby frame.
- [same-frame](same-frame/) contains the original lossless PNG pairs from the four gameplay views. Use those pairs to judge what the paint pass changed. The 1080p badlands and starter close-ups ran without offscreen history.
- [SHA256SUMS.txt](SHA256SUMS.txt) covers the viewer, scene index and all images in the ZIP.

For the next pass, hold the camera, clock, weather, resolution and texture pack steady. Keep the approved targets fixed and update the game captures after checking them in motion.
