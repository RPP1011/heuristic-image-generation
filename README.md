# Heuristic image generation

Ninety experiments in non-neural image generation and control. Try the [offline shoe studio](surface/shoe_studio.html) to edit generated shapes and surfaces, or read the [end-to-end comparison](surface/README.md).

![First 32 color draws from the program sampler](surface/generated.png)

## Text-to-image experiments

[Try Pigment](scenes/pigment90/README.md). Change the color or material of one object, examine the learned palette and replay the edit at 1024 × 1024. Compare the result with SANA-Sprint on the same prompts.

[Try Atlas](scenes/atlas89/README.md). See where words land in unseen photos, inspect a five-source patch program and test what happens when two objects exchange attributes.

[Try Infill](scenes/infill88/README.md). Hide part of a subject and compare the reconstructed shape with the original. Inspect where the same operation helps or hurts on 1024 × 1024 prompts against SANA-Sprint.

[Try Cutwork](scenes/cutwork87/README.md). Move individual subjects, inspect their masks and source credits, and export an edit for the offline CPU renderer. See what changes when the generator preserves the placement of a group.

[Try Relay](scenes/relay86/README.md). Inspect how a person and object move together. Swap the action words while keeping the rest of the scene fixed, and see how often the object stays recognizable.

[Try Folio](scenes/folio85/README.md). Swap a foreground object and inspect how the generator borrows placement and lighting from a masked scene. Compare the edit to a fresh plan for the second prompt.

[Try Stage](scenes/stage84/README.md). Switch a setting while keeping the foreground fixed. Trace the four masked photographs behind a scene and compare the results against Ground and SANA-Sprint.

[Try Ground](scenes/ground83/README.md). Toggle individual objects and the surfaces they rest on. A cross-catalog matching test measures duplicate counts and checks whether repairing a source improves the finished scene.

[Try Consensus](scenes/consensus82/README.md). Explore 1,617 source objects and trace a selected pair through deformation, texture mixing and placement. See where a clearer outline helps and where the finished scene loses the advantage.

[Try Enact](scenes/enact81/README.md). Change one word in a prompt and inspect how the skeleton or object positions respond. A separate test compares the chosen poses against 342 annotated examples.

[Try Figure](scenes/figure80/README.md). Inspect and edit the skeleton, five fitted outlines and lighting behind each person. A controlled test separates body shape from shading and measures where better recognition still fails to capture the caption.

[Try Context](scenes/context79/README.md). Follow a caption from an inferred object and pose to the final image. A masked-word test measures what the program can infer. A visual comparison tracks object recognition through five rendering stages and the final scene.

[Try Tableau](scenes/tableau78/README.md). Inspect how a caption retrieves whole layouts from 99,384 scenes. The three-object test shows where text improves placement. The image benchmark shows how often the renderer still misses the subject.

[Try Weave](scenes/weave77/README.md). Inspect how several photographs contribute to one generated object. A learned shape model improved held-out silhouette overlap, but the 12-pixel patch audit shows how much source detail survives.

[Try Inlay](scenes/inlay76/README.md). Edit 2,556 drawing programs in an offline browser studio. A separate placement rule improved spatial composition on two prompt sets. The general caption test still favors SANA-Sprint by a wide margin.

[Try Glaze](scenes/glaze75/README.md). Inspect a learned shading rule, edit 852 named materials and swap two object colors. Adding missing subjects filled 22 of 40 previously empty images in the broad test.

[Try Fresco](scenes/fresco74/README.md). Inspect and replay individual brushstrokes across an entire scene. Across six finishes, 102 of 192 broad images missed the correct caption every time. The failure analysis separates missing subjects from rendering problems.

[Try Grip](scenes/grip73/README.md). Move props between wrists, ankles and hips. Independent pose and mask detectors found the expected contact in 26 of 96 images versus 13 with the original layout and 53 for SANA-Sprint.

[Try Tessera](scenes/tessera72/README.md). Vary shape and color in learned regions without loading individual photographs or outlines. Regional controls help fit a known object, but independent sampling loses detail and scene recognition trails photo fusion.

[Try Alloy](scenes/alloy71/README.md). Inspect two registered source surfaces, the learned arrangement and the drawing order. On 96 pair images, refitting the composition raised close placements with both subjects detected from 5 to 15. SANA-Sprint reached 45.

[Try Marks](scenes/marks70/README.md). Edit a vocabulary of 256 learned marks and compare sampled detail, fitted detail and photographic textures with SANA-Sprint.

[Try Attach](scenes/attach69/README.md). Move a prop from head to hand, inspect learned contact points and compare 1,920 renders with SANA-Sprint.

[Try Lexicon](scenes/lexicon68/README.md). Trace how a phrase becomes a drawing, see which associations survive a confidence check and compare five methods on 192 new prompts.

[Try Contour](scenes/contour67/README.md). Reshape a drawing using learned silhouettes and compare recognition in isolation and in a complete scene. Two offline galleries preview 1,728 new benchmark renders.

[Try Constellation](scenes/constellation66/README.md). Move actors and objects as units, trace multi-object layouts and test previously unseen triples against SANA-Sprint.

[Try Vista](scenes/vista65/README.md). Inspect learned background regions, swap their materials and compare 1,728 renders with SANA-Sprint on 144 new prompts.

[Try Gesture](scenes/gesture64/README.md). Change an illustrated figure’s pose, move a hand or foot and compare seven CPU methods with new SANA-Sprint results on the same host.

[Try Scope](scenes/scope63/README.md). Change one object's color, adjust the placement learned from captioned images and inspect two sets of paired prompts against SANA-Sprint.

[Try Stream](scenes/stream62/README.md). Inspect continuous shape changes and compare nine CPU methods with a fresh SANA-Sprint run on the same host.

[Try Parts](scenes/parts61/README.md). Swap regions between drawings and inspect how cut boundaries change object recognition.

[Try Relief](scenes/relief60/README.md). Draw objects from editable polygons and strokes, adjust their tonal layers offline and compare them with the source-photo control.

[Try Contrast](scenes/contrast59/README.md). Inspect how much source texture survives blending and compare seven non-neural methods with SANA-Sprint on 240 prompts.

[Try Graft](scenes/graft58/README.md). Explore 740 object groups, reveal names learned from captions and test independent changes to a noun and its color.

[Try Pivot](scenes/pivot57/README.md). Move an intact prop to a joint, mask individual prompt words and compare 1024 px results with SANA-Sprint.

[Try Stencil](scenes/stencil/README.md). Edit the contact between a posed figure and an object, inspect the joints and compare masked backgrounds with SANA-Sprint.

[Try Splice with registered textures](scenes/splice55/README.md). Inspect how two examples combine into one subject, edit the split and compare source reuse and caption matching across 96 fresh prompts.

[Try Motif and Press](scenes/motif/README.md). Sample pooled shape models, edit vector contours and compare two CPU renderers against SANA-Sprint on fresh prompts.

[Try Weave and Cut](scenes/weave/README.md). Inspect texture patches and seams, replay a scene offline and compare source reuse on 96 new prompts with SANA-Sprint.

[Try Tandem](scenes/tandem/README.md). Adjust a learned person–object layout, switch actions on matched prompts and compare against one-step SANA-Sprint.

[Try Tailor](scenes/tailor/README.md). Compare articulated people with rigid fits, inspect 13-joint poses and review 1,536 images with SANA-Sprint.

[Try Cast](scenes/cast/README.md). Inspect which of six silhouettes a caption selects, edit the choice and compare 1,536 renders on 192 new prompts.

[Try Perch](scenes/perch/README.md). Reverse a spatial relation, inspect contact between subjects, or compare two generators in a randomized offline review.

[Try Splice](scenes/splice/README.md). Inspect how two or three photographs contribute to a subject, measure local reuse and compare four renderers with SANA-Sprint on 96 fresh prompts.

[Try Clarity](scenes/clarity/README.md). Isolate objects, change their brightness and color independently, and browse 96 new prompts side by side with SANA-Sprint.

[Try Anchor](scenes/anchor/README.md). Edit placement, shadows, light and texture. Compare 96 natural prompts against SANA-Sprint and inspect training photo reuse.

[Try Gather](scenes/gather/README.md). Inspect how groups form, drag individual members and compare counts and group geometry with grids and SANA-Sprint.

[Try Habitat](scenes/habitat/README.md). Change a scene without moving the foreground, trace the patches to their sources and compare the results with SANA-Sprint.

[Try Inlay](scenes/inlay/README.md). Edit individual texture regions and compare localized color changes against uniform tinting and SANA-Sprint.

[Try Fusion](scenes/fusion/README.md). Inspect the contribution of each training photograph and compare blended appearance against matched drawings and SANA-Sprint.

[Try the layout studio](scenes/syntax/README.md). Learn relative placement from captions and boxes. Test matched changes to direction, color and object identity against SANA-Sprint.

[Try the ink studio](scenes/ink/README.md). Toggle internal lines on the same drawing, rotate props into a pose and compare new scenes with SANA-Sprint on COCO and PartiPrompts.

[Try the grip studio](scenes/grip/README.md). Inspect how a person and a prop from separate examples fit together. Compare five renderers and SANA-Sprint across 96 held-out captions.

[Try the clay and pose studios](scenes/clay/README.md). Compare hollow and solid parts, rotate the light and inspect an articulated human pose selected from captioned training examples.

[Try the assembly studio](scenes/assembly/README.md). Transfer parts between drawings and inspect their placement, color and source strokes.

[Try the stroke studio](scenes/strokes/README.md). Edit a learned pen movement and see how a drawing changes when we withhold every example of the requested subject.

[Try the relief studio](scenes/relief/README.md). Inspect foreground lighting, change fine detail and compare object color with SANA-Sprint.

[Try the surface studio](scenes/surroundings/README.md). Change the surfaces around one subject or compare the learned selector with direct word overrides and SANA-Sprint.

[Try the world studio](scenes/world/README.md). Change the light and ground plane, then compare the same scene with one-step SANA-Sprint.

[Try the scene planner](scenes/frames/README.md). Compare learned scene layouts with manual plans and one-step SANA-Sprint on 96 fresh prompts.

[Try the actor studio](scenes/actors/README.md). Compare pose, scale and human appearance across 96 captions and one-step SANA-Sprint.

[Try the binding studio](scenes/binding/README.md). Swap part colors, inspect seating and compare paired scenes with SANA-Sprint.

[Try the region studio](scenes/regions/README.md). Inspect and edit color regions across 79 categories and compare with one-step SANA-Sprint.

[Try the furniture studio](scenes/furniture/README.md). Inspect the shape programs fitted to five classes of furniture and compare the same layouts with one-step SANA-Sprint.

[Try the support studio](scenes/support/README.md). Place an object on a surface, inspect its contact with the surface and compare procedural furniture with one-step SANA-Sprint.

[Try the camera studio](scenes/camera/README.md). Inspect learned framing cues, change the zoom and compare against one-step SANA-Sprint.

[Try the scenery studio](scenes/scenery/README.md). Recombine background regions and compare 96 new prompts against one-step SANA-Sprint.

[Try the part studio](scenes/structure/README.md). Swap the colors of named parts, inspect their sources and compare inferred and annotated regions with SANA-Sprint.

[Try the contour grammar studio](scenes/grammar/README.md). Inspect how a new outline chooses surface patterns from other examples and compare the result with one-step SANA-Sprint.

[Try the pattern studio](scenes/glyphs/README.md). Build foreground textures from a shared pattern library, inspect each scale and compare recognition and source reuse with the earlier renderer.

[Try the pose studio](scenes/interact/README.md). Inspect how caption words change a pose, trace contact between a joint and an object, and compare the results with SANA-Sprint on 64 natural captions.

[Try the view selection studio](scenes/views/README.md). Inspect three source textures, compare silhouettes across 79 classes and check spatial relations against SANA-Sprint.

[Try the scene planner](scenes/grounding/README.md). Inspect word scores and object boxes, compare 4,998 caption predictions and test whether reversing a relation changes the rendered image.

[Try the texture assembly studio](scenes/quilt/README.md). Fill an outline from three other photos, inspect the sources behind each region and compare nine methods on 64 new prompts.

[Explore the tone studio](scenes/levels/README.md). Edit shape and brightness layers independently, transfer palettes across classes and inspect how much source information survives in a 64-prompt comparison with SANA-Sprint.

[Explore the object form studio](scenes/forms/README.md). Adjust learned shape directions across 79 categories, inspect source reuse and compare the requested subjects with one-step SANA-Sprint.

[Explore the setting lab](scenes/settings/README.md). Change the background while preserving the subject, inspect predicted materials and compare 64 prompts with one-step SANA-Sprint.

[Try the articulated figure studio](scenes/articulation/README.md). Change the action while keeping the character fixed. Inspect 13 joint positions and compare all 56 prompts with one-step SANA-Sprint.

[Explore the relation planner](scenes/relations/README.md). Edit roles and spatial relationships, compare learned placement against fixed rules and inspect a 64-prompt study with one-step SANA-Sprint.

[Try the multiscale surface generator](scenes/surface_parts/README.md). Compare predicted detail with encoded source patterns, inspect the prompt failures and browse 32 fresh prompts rendered alongside one-step SANA-Sprint.

[Build the offline vector studio](scenes/vector/README.md). Swap parts between objects, inspect source contributions and export SVGs. A controlled experiment tests whether recognition changes when the renderer joins fragments from different photos.

[Inspect the paired scene study](scenes/context/README.md). It compares settings, relationships, color binding and open-ended prompts against one-step SANA-Sprint, with separate measurements of source reuse and resource costs.

[Compare the non-neural scene models with SANA-Sprint](scenes/README.md). The photo blend scores 0.729 on GenEval. A smaller CPU model generates from grouped object templates without loading a bank of photos. Both have a limited object vocabulary.

## Run the interactive demos

Download the prebuilt pet gallery, shoe studio, shoe atlas or shape editor below and open them locally. To build the other four pages, run the following from the repository root with Python 3.12. Open the generated HTML files in a browser. Each page embeds its own weights and runs offline. Building the demos requires no GPU or source dataset.

```sh
python -m pip install numpy pillow
python build_demos.py
```

| Experiment | Generated page | Included materials |
|---|---|---|
| [Fashion-MNIST](atelier/README.md) | `atelier/fashion_lab.html` | 28 × 28 grayscale sampler, training loop and model selection |
| [Color shoes](shoe_generator/README.md) | `shoe_generator/shoe_lab.html` | 64 × 64 generator, accepted checkpoints and inspectable patch refinements |
| [Feature controls](shoe_disentanglement/README.md) | `shoe_disentanglement/shoe_controls.html` | Interactive solver, C++ renderer, calibration and evaluation code, raw measurements |
| [Factorized shoes](factorized/README.md) | `factorized/factor_lab.html` | Swap five components, solve for traits and test what a single image reveals |
| [Shoe grammar](shoe_grammar/README.md) | [shoe_atlas.html](shoe_grammar/shoe_atlas.html) | Prebuilt offline atlas of 248 learned geometric rules and generated silhouettes |
| [Parameterized operations](parametric/README.md) | [shape_programs.html](parametric/shape_programs.html) | Edit learned strokes and compose new shapes. Export JSON and SVG. |
| [Color from shape programs](surface/README.md) | [shoe_studio.html](surface/shoe_studio.html) | 48 editable shapes, three synthesized surfaces each, recoloring and PNG export |
| [Transfer to cats and dogs](pets/README.md) | [pet_gallery.html](pets/pet_gallery.html) | Inspect shoe rules applied to pet portraits, compare source weights and see results without species labels |

Each experiment has its own working directory. Follow its README for training, evaluation and test dependencies.

## How independent are the controls?

The solver estimates each shoe's local response to changes in its PCA coordinates. It adjusts the coordinates until the measured properties approach the requested values. The solver keeps the style and random texture draws fixed.

On the same 3,168 single-feature requests, the 12-control solver with a second correction passed 94.2% when judged on its 12 targets. Checking four more properties reduced that figure to 17.9%. Explicitly optimizing all 16 brought it to 68.6% on those same requests. When all 16 properties were themselves tested as edit targets, 60.4% of 4,224 attempts passed. Success requires every measured change to be within 0.15 within-style standard deviations of its goal for a requested step of ±0.60.

![Mean changes in measured properties](shoe_disentanglement/feature_response.png)

These are measurements on generated images. Visually meaningful changes can still escape the measured properties. See the [protocol and limitations](shoe_disentanglement/README.md) for details.

## Data and use

The repository contains learned parameters, generated examples and measurements. Original dataset photos are excluded. The shoe experiments use [UT Zappos50K](https://vision.cs.utexas.edu/projects/finegrained/utzap50k/) by Aron Yu and Kristen Grauman for academic, non-commercial research. The clothing experiment uses [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) by Han Xiao, Kashif Rasul and Roland Vollgraf.
